import os
import sys
import json
import hmac
import hashlib
import subprocess as sp
import xmlrpc.client as Client
import threading as thread
import socket
from xmlrpc.server import SimpleXMLRPCServer as Server, SimpleXMLRPCRequestHandler
from socketserver import ThreadingMixIn
import queue
import uuid
import time
import AITrainer

# Ensure console output is line-buffered so worker logs appear immediately
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

# Optional shared secret for HMAC-SHA256 request authentication & integrity checks
AUTH_SECRET = os.environ.get("GRIDAPP_AUTH_KEY") or None
_AUTH_REPLAY_WINDOW_S = 120.0
_seen_nonces = {}
_nonce_lock = thread.Lock()

# Thread-local storage to track per-request client IP and outbound transfer stats
_thread_local = thread.local()

# Shared state for tracking file uploads and worker queue depth across threads
_upload_tracker = {}
_reported_uploads = set()
_upload_lock = thread.Lock()

_queue_lock = thread.Lock()
_queued_count = 0
_enqueued_jobs = {}


# ==============================================================================
# UTILITY, NETWORKING, & SECURITY FUNCTIONS
# ==============================================================================

def format_bytes(num_bytes):
    """Formats a raw byte count into a human-readable string (B, KB, or MB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def get_local_ip():
    """Detects and returns the active local LAN IP address of this machine."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        try:
            return str(socket.gethostbyname(socket.gethostname()))
        except Exception:
            return "127.0.0.1"


def get_subnet_prefix():
    """
    Dynamically fetches the current Master IP's first 3 octets (e.g. '192.168.1.')
    each time an IP is added or removed so network changes are handled automatically.
    """
    local_ip = get_local_ip()
    return '.'.join(local_ip.split('.')[:-1]) + '.'


def resolve_worker_ip(user_input):
    """
    Converts a user-entered host octet (e.g. '42') into a full IP address using
    the current Master subnet prefix, while also supporting 'localhost' or full IPs.
    """
    val = user_input.strip()
    if val == "localhost" or "." in val or ":" in val:
        return val
    return get_subnet_prefix() + val


def compute_hmac_token(secret, *fields):
    """Generates a timestamped, nonce-protected HMAC-SHA256 auth token."""
    if not secret:
        return None
    ts = f"{time.time():.3f}"
    nonce = uuid.uuid4().hex
    payload = "|".join([ts, nonce] + [str(f) for f in fields]).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return {"ts": ts, "nonce": nonce, "sig": sig}


def verify_hmac_token(secret, auth, *fields):
    """
    Verifies an incoming HMAC-SHA256 token against replay window and nonce cache.
    No-op when `secret` is None (default unauthenticated classroom LAN mode).
    """
    if not secret:
        return True
    if not isinstance(auth, dict):
        raise PermissionError("Unauthorized RPC: missing HMAC authentication token.")
    ts_str = str(auth.get("ts", ""))
    nonce = str(auth.get("nonce", ""))
    sig = str(auth.get("sig", ""))
    try:
        ts_val = float(ts_str)
    except ValueError:
        raise PermissionError("Unauthorized RPC: invalid timestamp.")

    now = time.time()
    if abs(now - ts_val) > _AUTH_REPLAY_WINDOW_S:
        raise PermissionError("Unauthorized RPC: expired timestamp (replay check).")

    with _nonce_lock:
        # Prune stale nonces outside replay window
        expired = [k for k, t in _seen_nonces.items() if (now - t) > _AUTH_REPLAY_WINDOW_S]
        for k in expired:
            del _seen_nonces[k]
        if nonce in _seen_nonces:
            raise PermissionError("Unauthorized RPC: duplicate nonce (replay detected).")
        _seen_nonces[nonce] = now

    payload = "|".join([ts_str, nonce] + [str(f) for f in fields]).encode("utf-8")
    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        raise PermissionError("Unauthorized RPC: HMAC signature mismatch.")
    return True


class TimeoutTransport(Client.Transport):
    """XML-RPC HTTP transport with an explicit socket timeout to prevent hangs."""
    def __init__(self, timeout=60.0, use_datetime=False, use_builtin_types=False):
        super().__init__(use_datetime=use_datetime, use_builtin_types=use_builtin_types)
        self.timeout = timeout

    def make_connection(self, host):
        conn = super().make_connection(host)
        conn.timeout = self.timeout
        return conn


def make_worker_proxy(ip, port=8000, timeout=60.0):
    """Creates a timeout-protected XML-RPC ServerProxy for a Worker endpoint."""
    endpoint = str(ip).strip()
    url = f"http://{endpoint}" if ":" in endpoint else f"http://{endpoint}:{port}"
    return Client.ServerProxy(url, transport=TimeoutTransport(timeout=timeout), allow_none=True)


# ==============================================================================
# XML-RPC SERVER & REQUEST HANDLER CLASSES
# ==============================================================================

class CleanRequestHandler(SimpleXMLRPCRequestHandler):
    """
    Custom XML-RPC request handler that records the caller's IP address,
    suppresses noisy default HTTP logs, and prints outbound transfer stats
    when a job finishes sending its response back to the Master.
    """
    quiet = False

    def do_POST(self):
        client_ip = self.client_address[0]
        _thread_local.client_ip = client_ip
        _thread_local.is_job_request = False
        _thread_local.response_len = 0
        super().do_POST()
        if getattr(_thread_local, "is_job_request", False) and not self.quiet:
            job_name = getattr(_thread_local, "job_name", "Job")
            send_time = max(0.001, time.time() - getattr(_thread_local, "job_done_time", time.time()))
            resp_size = getattr(_thread_local, "response_len", 0)
            print(f"[TRANSFER OUT] Sent {job_name} response to {client_ip} | Size: {format_bytes(resp_size)} | Outbound Transfer: {send_time:.2f}s", flush=True)

    def log_message(self, format, *args):
        # Suppress raw HTTP POST logs to keep the worker console clean
        pass


class ThreadedXMLRPCServer(ThreadingMixIn, Server):
    """Multi-threaded XML-RPC server that handles concurrent uploads and requests."""
    daemon_threads = True
    allow_reuse_address = True


# ==============================================================================
# GLOBAL MASTER & WORKER CONFIGURATION VARIABLES
# ==============================================================================

wkr_ips = set()                       # Set of verified Worker IP addresses
wkr_specs = {}                        # Dict mapping verified Worker IP -> hardware specs dict
handshake_script = "Handshake.py"     # Node Spec Handshake & hardware profiler script
job_queue = queue.Queue()             # FIFO queue holding jobs waiting to execute on Worker

# Configurable paths for Single Job and AI Training (passed to AITrainer)
single_script_path = "Script.py"
ai_script_path = "ai_script.py"
ai_data_path = "ai_data.txt"
TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Temp_Jobs")
os.makedirs(TEMP_DIR, exist_ok=True)


# ==============================================================================
# FILE TRANSFER & WORKER EXECUTION FUNCTIONS
# ==============================================================================

def upload_chunk(filename, chunk, mode, is_last=None, job_id=None, job_name=None, auth=None, server_secret=None, quiet=False):
    """
    RPC function called on the Worker to receive a file chunk from the Master.
    - Verifies optional HMAC-SHA256 integrity/auth token when configured.
    - On the first chunk ('wb'), registers the job in the queue and logs '[QUEUE +1]'.
    - Writes the chunk bytes into the isolated 'Temp_Jobs/' directory.
    - On the final chunk (is_last=True), logs the completed transfer stats.
    """
    global _queued_count
    client_ip = getattr(_thread_local, "client_ip", "Unknown")
    base_name = os.path.basename(filename)
    data = chunk.data if hasattr(chunk, "data") else chunk

    secret = server_secret if server_secret is not None else AUTH_SECRET
    if secret:
        data_hash = hashlib.sha256(data).hexdigest()
        verify_hmac_token(secret, auth, "upload_chunk", base_name, mode, str(bool(is_last)), str(job_id or ""), data_hash)

    os.makedirs(TEMP_DIR, exist_ok=True)
    filepath = os.path.join(TEMP_DIR, base_name)

    with _upload_lock:
        now = time.time()
        is_first_chunk = (mode == "wb" or base_name not in _upload_tracker)
        if is_first_chunk:
            _reported_uploads.discard(base_name)
            _upload_tracker[base_name] = {"start": now, "bytes": len(data), "last": now}
        else:
            _upload_tracker[base_name]["bytes"] += len(data)
            _upload_tracker[base_name]["last"] = now

    if is_first_chunk:
        key = job_id if job_id else base_name
        with _queue_lock:
            if key not in _enqueued_jobs and (job_id or base_name.startswith("temp_")):
                resolved_name = job_name or ("Node Spec Handshake" if base_name == "temp_handshake.py" else f"Job ({base_name})")
                _enqueued_jobs[key] = resolved_name
                _queued_count += 1
                if not quiet:
                    print(f"[QUEUE +1    ] Enqueued {resolved_name} from {client_ip} | Queue Size: {_queued_count}", flush=True)
        if not quiet:
            print(f"[TRANSFER IN ] Receiving {base_name} from {client_ip}...", flush=True)

    with open(filepath, mode) as f:
        f.write(data)

    finished = is_last if is_last is not None else (len(data) < (1024 * 1024))
    if finished:
        report_inbound_transfer(base_name, client_ip, quiet=quiet)

    return True


def report_inbound_transfer(filename, client_ip, quiet=False):
    """Logs the total size and transfer duration once a file finishes uploading to the Worker."""
    with _upload_lock:
        if filename in _reported_uploads:
            return
        info = _upload_tracker.pop(filename, None)
        if info is not None:
            _reported_uploads.add(filename)

    if info and not quiet:
        elapsed = max(0.001, info["last"] - info["start"])
        print(f"[TRANSFER IN ] Received {filename} from {client_ip} | Size: {format_bytes(info['bytes'])} | Inbound Transfer: {elapsed:.2f}s", flush=True)


def upload_file_in_chunks(worker, local_path, remote_filename, job_id=None, job_name=None,
                          chunk_size=1024 * 1024, auth_secret=None, quiet=False):
    """
    Master-side function that reads a local file in configurable binary chunks
    (default 1 MB) and streams it to the Worker via 'upload_chunk'.
    """
    t0 = time.time()
    total_bytes = 0
    file_size = os.path.getsize(local_path)
    secret = auth_secret if auth_secret is not None else AUTH_SECRET
    base_remote = os.path.basename(remote_filename)

    with open(local_path, "rb") as f:
        mode = "wb"
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                if total_bytes == 0:
                    tok = compute_hmac_token(secret, "upload_chunk", base_remote, mode, "True", str(job_id or ""), hashlib.sha256(b"").hexdigest())
                    if tok is not None:
                        worker.upload_chunk(base_remote, Client.Binary(b""), mode, True, job_id, job_name, tok)
                    else:
                        worker.upload_chunk(base_remote, Client.Binary(b""), mode, True, job_id, job_name)
                break
            total_bytes += len(chunk)
            is_last = total_bytes >= file_size
            if secret:
                data_hash = hashlib.sha256(chunk).hexdigest()
                tok = compute_hmac_token(secret, "upload_chunk", base_remote, mode, str(bool(is_last)), str(job_id or ""), data_hash)
                worker.upload_chunk(base_remote, Client.Binary(chunk), mode, is_last, job_id, job_name, tok)
            else:
                worker.upload_chunk(base_remote, Client.Binary(chunk), mode, is_last, job_id, job_name)
            mode = "ab"
    elapsed = max(0.001, time.time() - t0)
    if not quiet:
        print(f"[TRANSFER OUT] Uploaded {base_remote} | Size: {format_bytes(total_bytes)} | Upload Time: {elapsed:.2f}s", flush=True)


def _run_job_file(filepath):
    """
    Executes a received Python script in a subprocess on the Worker, deletes
    the temporary script file afterward, and returns its console output.
    """
    result = sp.run([sys.executable, filepath], capture_output=True, text=True)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except OSError:
            pass
    if result.returncode != 0 and result.stderr:
        return (result.stdout + result.stderr) if result.stdout else result.stderr
    return result.stdout


def execute_job(job_target="temp_job.py", job_id=None, auth=None, server_secret=None, target_queue=None, quiet=False):
    """
    RPC function called on the Worker to place an uploaded script into the
    execution queue, wait for a worker consumer thread to run it, and
    return the resulting output to the Master.
    """
    global _queued_count
    client_ip = getattr(_thread_local, "client_ip", "Unknown")
    base_name = os.path.basename(job_target)

    secret = server_secret if server_secret is not None else AUTH_SECRET
    if secret:
        verify_hmac_token(secret, auth, "execute_job", base_name, str(job_id or ""))

    os.makedirs(TEMP_DIR, exist_ok=True)
    target_path = os.path.join(TEMP_DIR, base_name)

    report_inbound_transfer(base_name, client_ip, quiet=quiet)

    key = job_id if (job_id and job_id in _enqueued_jobs) else base_name
    with _queue_lock:
        job_name = _enqueued_jobs.pop(key, None)
        if not job_name:
            job_name = "Node Spec Handshake" if base_name == "temp_handshake.py" else f"Job ({base_name})"
            _queued_count += 1
            if not quiet:
                print(f"[QUEUE +1    ] Enqueued {job_name} from {client_ip} | Queue Size: {_queued_count}", flush=True)

    q_obj = target_queue if target_queue is not None else job_queue
    res_q = queue.Queue()
    q_obj.put((_run_job_file, (target_path,), res_q, client_ip, job_name))

    success, result = res_q.get()

    _thread_local.is_job_request = True
    _thread_local.job_name = job_name
    _thread_local.job_done_time = time.time()
    _thread_local.response_len = len(result.encode("utf-8")) if isinstance(result, str) else 0

    if not success:
        raise Exception(result)
    return result


def get_queue_size():
    """RPC function returning the current number of queued jobs on the Worker."""
    with _queue_lock:
        return _queued_count


def ping():
    """Lightweight health-check RPC confirming Worker liveness and queue depth."""
    return {"status": "OK", "queue_size": get_queue_size()}


# ==============================================================================
# MASTER DISPATCH & MANAGEMENT MENU FUNCTIONS
# ==============================================================================

def helper(i, ip, scriptpath, timeout=60.0):
    """
    Master-side dispatcher that connects to a specific Worker IP:
    - i == 0: Sends 'Handshake.py' (Node Spec Handshake) to verify the Worker is
              online and fetch its hardware specs. Only adds the IP to wkr_ips
              if the handshake succeeds.
    - i == 1: Uploads and executes a standard single Python job on the Worker.
    """
    if not os.path.isabs(scriptpath):
        scriptpath = os.path.join(os.path.dirname(__file__), scriptpath)

    try:
        worker = make_worker_proxy(ip, timeout=timeout)
        uid = uuid.uuid4().hex[:8]
        job_id = f"job_{uid}"

        if i == 0:
            upload_file_in_chunks(worker, scriptpath, "temp_handshake.py", job_id=job_id, job_name="Node Spec Handshake")
            t_call = time.time()
            if AUTH_SECRET:
                tok = compute_hmac_token(AUTH_SECRET, "execute_job", "temp_handshake.py", job_id)
                response = worker.execute_job("temp_handshake.py", job_id, tok)
            else:
                response = worker.execute_job("temp_handshake.py", job_id)
            rt = time.time() - t_call
            print(f"[TRANSFER IN ] Received response from {ip} | Size: {format_bytes(len(response))} | Round-Trip: {rt:.2f}s", flush=True)

            marker = "HANDSHAKE_SPECS:"
            specs = None
            for line in response.splitlines():
                if line.strip().startswith(marker):
                    specs = json.loads(line.strip()[len(marker):])
                    break

            if specs and specs.get("status") == "ONLINE":
                wkr_ips.add(ip)
                wkr_specs[ip] = specs
                mflops = specs.get("sustained_mflops", specs.get("cpu_mops", 0))
                print(
                    f"Worker {ip} is online and verified! | "
                    f"CPU: {specs['cores']} Cores ({mflops} MFLOPS) | "
                    f"RAM: {specs['avail_ram_gb']}/{specs['total_ram_gb']} GB Free | "
                    f"Spec Score: {specs['spec_score']}",
                    flush=True,
                )
            else:
                print(f"Handshake failed: Worker {ip} returned unexpected output ({response.strip()}). IP was NOT added.", flush=True)

        elif i == 1:
            print(f"Uploading script to {ip}...", flush=True)
            job_file = f"temp_job_{uid}.py"
            job_name = f"Job ({job_file})"
            upload_file_in_chunks(worker, scriptpath, job_file, job_id=job_id, job_name=job_name)
            t_call = time.time()
            if AUTH_SECRET:
                tok = compute_hmac_token(AUTH_SECRET, "execute_job", job_file, job_id)
                response = worker.execute_job(job_file, job_id, tok)
            else:
                response = worker.execute_job(job_file, job_id)
            rt = time.time() - t_call
            print(f"[TRANSFER IN ] Received response from {ip} | Size: {format_bytes(len(response))} | Round-Trip: {rt:.2f}s", flush=True)
            print(f"Worker output from {ip}:\n{response}", flush=True)

    except Exception as e:
        print(f"Error connecting to worker {ip}: {e}", flush=True)
        if i == 0:
            print(f"Handshake failed for {ip}. Worker was NOT added to the active list.", flush=True)


def single_job(name=None):
    """
    Sends a single Python script in parallel threads to all registered Workers
    and waits for all Workers to finish executing it.
    """
    if not wkr_ips:
        print("Error: No worker IPs added. Please add at least one worker IP first.")
        return

    script_to_run = name if name else single_script_path
    print(f"Starting distributed single job using script '{script_to_run}'...")
    scriptdir = os.path.dirname(__file__)
    scriptpath = script_to_run if os.path.isabs(script_to_run) else os.path.join(scriptdir, script_to_run)
    if not os.path.exists(scriptpath):
        print(f"Error: Script file '{scriptpath}' not found.")
        return

    print("Sending job...")
    threads = [thread.Thread(target=helper, args=(1, ip, scriptpath)) for ip in list(wkr_ips)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def Menu():
    """
    Interactive console menu for Master node management:
    Allows adding/removing Worker IPs (dynamically resolving the local subnet
    prefix each time), viewing Worker hardware specs, configuring script paths,
    and launching Single Jobs or Distributed AI Training (via AITrainer.py).
    """
    global single_script_path, ai_script_path, ai_data_path
    while True:
        print("\n--- Master Node Management ---")
        print("(A)dd an IP")
        print("(R)emove an IP")
        print("(V)iew current IPs & Specs")
        print("(C)hange Script / Path")
        print("(S)tart Job")
        print("(Q)uit to Main Menu")
        menu_choice = input("Select an option: ").strip().upper()

        if menu_choice == 'A':
            ip_input = input("Enter the Worker IP to add (last octet, e.g. 42): ").strip()
            if not ip_input:
                continue
            new_ip = resolve_worker_ip(ip_input)
            helper(0, new_ip, handshake_script)

        elif menu_choice == 'R':
            del_input = input("Enter the Worker IP to remove (last octet, e.g. 42): ").strip()
            if not del_input:
                continue
            candidate_ip = resolve_worker_ip(del_input)
            target_ip = None
            if candidate_ip in wkr_ips:
                target_ip = candidate_ip
            else:
                for existing_ip in wkr_ips:
                    if existing_ip == del_input or existing_ip.split('.')[-1] == del_input:
                        target_ip = existing_ip
                        break

            if target_ip:
                wkr_ips.remove(target_ip)
                wkr_specs.pop(target_ip, None)
                print(f"Removed {target_ip}.")
            else:
                print(f"Error: Worker '{del_input}' not found in the active list.")

        elif menu_choice == 'V':
            if not wkr_ips:
                print("No active Workers currently registered.")
            else:
                print("\n--- Connected Workers & Hardware Specs ---")
                for ip in sorted(wkr_ips):
                    sp_info = wkr_specs.get(ip)
                    if sp_info:
                        mflops = sp_info.get("sustained_mflops", sp_info.get("cpu_mops", 0))
                        print(
                            f"  * {ip} (Octet: {ip.split('.')[-1]}) -> "
                            f"CPU: {sp_info['cores']} Cores ({mflops} MFLOPS) | "
                            f"RAM: {sp_info['avail_ram_gb']}/{sp_info['total_ram_gb']} GB | "
                            f"Spec Score: {sp_info['spec_score']}"
                        )
                    else:
                        print(f"  * {ip}")

        elif menu_choice == 'C':
            print("\n--- Configure Scripts & Paths ---")
            print(f"1. Single Job Script   : {single_script_path}")
            print(f"2. AI Training Script  : {ai_script_path}")
            print(f"3. AI Training Dataset : {ai_data_path}")
            print("4. Switch AI to ai_script.py / ai_data.txt")
            print("5. Reset Single Job to Script.py")
            print("6. Back to Master Menu")
            cfg = input("Select option (1-6): ").strip()
            if cfg == '1':
                val = input("Enter path/filename for Single Job script: ").strip()
                if val:
                    single_script_path = val
            elif cfg == '2':
                val = input("Enter path/filename for AI Training script: ").strip()
                if val:
                    ai_script_path = val
            elif cfg == '3':
                val = input("Enter path/filename for AI Training dataset: ").strip()
                if val:
                    ai_data_path = val
            elif cfg == '4':
                ai_script_path, ai_data_path = "ai_script.py", "ai_data.txt"
                print("AI job configured to use: ai_script.py and ai_data.txt")
            elif cfg == '5':
                single_script_path = "Script.py"
                print("Single Job script reset to: Script.py")

        elif menu_choice == 'S':
            print("Single task, type (S)ingle")
            print("AI train, type (A)I")
            c = input("Choice: ").strip().upper()
            if c == 'S':
                single_job()
            elif c == 'A':
                AITrainer.start_ai_training(
                    wkr_ips, ai_script_path, ai_data_path,
                    upload_file_in_chunks, format_bytes, wkr_specs,
                    proxy_fn=make_worker_proxy, auth_secret=AUTH_SECRET,
                    hmac_fn=compute_hmac_token,
                )
            else:
                print("Invalid choice")

        elif menu_choice == 'Q':
            print("Exiting Master mode...")
            break
        else:
            print("Invalid choice, please try again.")


# ==============================================================================
# WORKER SERVER MODE
# ==============================================================================

def start_worker_server(host="0.0.0.0", port=8000, max_concurrent_jobs=1, quiet=False, auth_secret=None):
    """
    Starts a Worker XML-RPC server and `max_concurrent_jobs` consumer threads
    (default 1 = sequential FIFO execution). Returns (server, stop_fn).
    """
    stop_event = thread.Event()
    local_queue = queue.Queue()
    secret = auth_secret if auth_secret is not None else AUTH_SECRET

    class Handler(CleanRequestHandler):
        pass
    Handler.quiet = quiet

    def process_queue():
        global _queued_count
        while not stop_event.is_set():
            try:
                func, args, res_q, client_ip, job_name = local_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            with _queue_lock:
                _queued_count = max(0, _queued_count - 1)
                q_remaining = _queued_count
            if not quiet:
                print(f"[EXECUTE     ] Starting {job_name} from {client_ip} | Queue Remaining: {q_remaining}", flush=True)

            start_time = time.time()
            try:
                result = func(*args)
                elapsed = time.time() - start_time
                with _queue_lock:
                    q_size = _queued_count
                if not quiet:
                    print(f"[SUCCESS     ] Completed {job_name} from {client_ip} | Execution Time: {elapsed:.2f}s | Queue Size: {q_size}", flush=True)
                res_q.put((True, result))
            except Exception as e:
                elapsed = time.time() - start_time
                with _queue_lock:
                    q_size = _queued_count
                if not quiet:
                    print(f"[ERROR       ] Failed {job_name} from {client_ip} | Execution Time: {elapsed:.2f}s | Error: {e} | Queue Size: {q_size}", flush=True)
                res_q.put((False, str(e)))
            finally:
                local_queue.task_done()

    worker_threads = []
    for _ in range(max(1, int(max_concurrent_jobs))):
        t = thread.Thread(target=process_queue, daemon=True)
        t.start()
        worker_threads.append(t)

    server = ThreadedXMLRPCServer((host, int(port)), requestHandler=Handler, allow_none=True, logRequests=False)
    server.register_function(
        lambda fn, ch, m, il=None, ji=None, jn=None, a=None: upload_chunk(fn, ch, m, il, ji, jn, a, server_secret=secret, quiet=quiet),
        "upload_chunk",
    )
    server.register_function(
        lambda jt="temp_job.py", ji=None, a=None: execute_job(jt, ji, a, server_secret=secret, target_queue=local_queue, quiet=quiet),
        "execute_job",
    )
    server.register_function(get_queue_size, "get_queue_size")
    server.register_function(ping, "ping")

    server_thread = thread.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    def stop_fn():
        server.shutdown()
        server_thread.join(timeout=3)
        try:
            server.server_close()
        except Exception:
            pass
        stop_event.set()
        for wt in worker_threads:
            wt.join(timeout=2)

    return server, stop_fn


def worker(port=8000, max_concurrent_jobs=1):
    """
    Starts the interactive Worker node on the specified port until [ENTER] is pressed.
    """
    worker_ip = get_local_ip()

    print("\n" + "=" * 62)
    print("                 WORKER NODE ONLINE")
    print(f"   Worker IP : {worker_ip} (Host Octet: {worker_ip.split('.')[-1]})")
    print(f"   Listening on Port {port} | Queue Workers: {max_concurrent_jobs}")
    print(f"   Auth Mode : {'HMAC-SHA256 Enabled' if AUTH_SECRET else 'Open LAN (No GRIDAPP_AUTH_KEY)'}")
    print("   Press [ENTER] at any time to stop worker mode.")
    print("=" * 62 + "\n")

    _, stop_fn = start_worker_server(host="0.0.0.0", port=port, max_concurrent_jobs=max_concurrent_jobs, quiet=False)
    input()
    print("\nShutting down worker node...")
    stop_fn()
    print("Worker stopped successfully.\n")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        p = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
        mc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        _, _stop = start_worker_server(host="127.0.0.1", port=p, max_concurrent_jobs=mc, quiet=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            _stop()
    else:
        while True:
            print("Run this laptop as (M)aster, (W)orker or (Q)uit Program?")
            ch = input("Select an option: ").strip().upper()
            if ch == 'Q':
                break
            elif ch == 'W':
                worker()
            elif ch == 'M':
                Menu()
            else:
                print("Invalid choice.")
