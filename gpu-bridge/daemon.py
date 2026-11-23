#!/usr/bin/env python3
"""GPU-side daemon that polls for and executes tasks from the shared filesystem."""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from cluster_runtime import (
    ClusterAgent,
    ClusterCoordinator,
    ClusterPaths,
    atomic_write_json,
    default_advertise_address,
    discover_gpu_slots,
)

BASE_DIR = Path(__file__).resolve().parent
TASKS_DIR = BASE_DIR / "tasks"
LOGS_DIR = BASE_DIR / "logs"
NODES_DIR = BASE_DIR / "nodes"
LEGACY_PID_FILE = BASE_DIR / "daemon.pid"
POLL_INTERVAL = 1
MAX_WORKERS = 4

running = True
active_processes = {}  # task_id -> subprocess.Popen
lock = threading.Lock()
history_lock = threading.Lock()
idle_lock = threading.Lock()
idle_process = None


def validate_node_id(node_id):
    if not node_id or any(c in node_id for c in "/\\") or node_id in (".", ".."):
        raise ValueError("node id must be a non-empty name without path separators")
    return node_id


def node_dir(node_id):
    return NODES_DIR / validate_node_id(node_id)


def node_monitor_file(node_id):
    return node_dir(node_id) / "monitor.json"


def node_pid_file(node_id):
    return node_dir(node_id) / "daemon.pid"


def sig_handler(signum, frame):
    global running
    running = False


def default_idle_gpu_command():
    code = """
import time
try:
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        print("idle gpu burn: cuda is not available", flush=True)
        while True:
            time.sleep(3600)
    tensors = [torch.randn((4096, 4096), device=f"cuda:{i}") for i in range(torch.cuda.device_count())]
    print(f"idle gpu burn: running on {len(tensors)} gpu(s)", flush=True)
    while True:
        for i, tensor in enumerate(tensors):
            tensors[i] = tensor @ tensor
        torch.cuda.synchronize()
except Exception as exc:
    print(f"idle gpu burn failed: {exc}", flush=True)
    time.sleep(3600)
""".strip()
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}"


def read_meta(task_dir):
    meta_path = task_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def write_meta(task_dir, meta):
    tmp = task_dir / "meta.json.tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    tmp.rename(task_dir / "meta.json")


def write_result(task_dir, exit_code):
    result = {
        "exit_code": exit_code,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = task_dir / "result.json.tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    tmp.rename(task_dir / "result.json")


def pipe_to_files(pipe, paths):
    """Read from pipe and write to multiple files simultaneously."""
    files = [open(p, "ab") for p in paths]
    try:
        for line in iter(pipe.readline, b""):
            for f in files:
                f.write(line)
                f.flush()
    finally:
        pipe.close()
        for f in files:
            f.close()


def kill_process_group(proc, grace_seconds=5):
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        return
    deadline = time.time() + grace_seconds
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def start_idle_workload(command, working_dir, node_id):
    global idle_process
    if not command:
        return
    with idle_lock:
        if idle_process and idle_process.poll() is None:
            return
        idle_dir = node_dir(node_id)
        idle_dir.mkdir(parents=True, exist_ok=True)
        idle_log = idle_dir / "idle.log"
        try:
            log_file = open(idle_log, "ab")
            proc = subprocess.Popen(
                command,
                shell=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=working_dir,
                env=os.environ.copy(),
                start_new_session=True,
            )
            log_file.close()
            idle_process = proc
            print(f"Started idle workload (PID {proc.pid}).")
        except Exception as e:
            idle_process = None
            with open(idle_log, "ab") as f:
                f.write(f"Failed to start idle workload: {e}\n".encode())


def stop_idle_workload():
    global idle_process
    with idle_lock:
        proc = idle_process
        idle_process = None
    if proc and proc.poll() is None:
        print(f"Stopping idle workload (PID {proc.pid}).")
        kill_process_group(proc)


def idle_running():
    with idle_lock:
        return bool(idle_process and idle_process.poll() is None)


def append_history(meta, exit_code):
    """Append a completed task record to history.jsonl."""
    record = {
        "id": meta["id"],
        "type": meta.get("type", "shell"),
        "command": meta.get("command", ""),
        "status": meta.get("status", "unknown"),
        "created_at": meta.get("created_at", ""),
        "started_at": meta.get("started_at", ""),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "exit_code": exit_code,
        "working_dir": meta.get("working_dir", ""),
        "target_node": meta.get("target_node", ""),
        "worker_node": meta.get("worker_node", ""),
    }
    history_path = LOGS_DIR / "history.jsonl"
    with history_lock:
        with open(history_path, "a") as f:
            f.write(json.dumps(record) + "\n")


def execute_task(task_dir, meta, node_id):
    task_id = meta["id"]
    meta["status"] = "running"
    meta["worker_node"] = node_id
    meta["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_meta(task_dir, meta)

    # Create persistent log directory
    log_dir = LOGS_DIR / task_id
    log_dir.mkdir(parents=True, exist_ok=True)

    task_type = meta.get("type", "shell")
    working_dir = meta.get("working_dir", str(BASE_DIR.parent))
    timeout = meta.get("timeout", 300)
    env = os.environ.copy()
    env.update(meta.get("env", {}))

    output_task = task_dir / "output.log"
    output_log = log_dir / "output.log"

    try:
        if task_type == "shell":
            cmd = meta["command"]
            proc = subprocess.Popen(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                cwd=working_dir, env=env, start_new_session=True,
            )
        elif task_type == "python":
            script = task_dir / "script.py"
            proc = subprocess.Popen(
                [sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                cwd=working_dir, env=env, start_new_session=True,
            )
        elif task_type == "file_sync":
            target = meta["command"]
            src_dir = task_dir / "files"
            os.makedirs(target, exist_ok=True)
            import shutil
            for item in src_dir.iterdir():
                dest = os.path.join(target, item.name)
                if item.is_dir():
                    shutil.copytree(str(item), dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(str(item), dest)
            meta["status"] = "done"
            write_meta(task_dir, meta)
            write_result(task_dir, 0)
            output_task.touch()
            output_log.touch()
            append_history(meta, 0)
            return
        else:
            meta["status"] = "failed"
            write_meta(task_dir, meta)
            write_result(task_dir, -1)
            err_msg = f"Unknown task type: {task_type}\n"
            for p in (output_task, output_log):
                with open(p, "w") as f:
                    f.write(err_msg)
            append_history(meta, -1)
            return
    except Exception as e:
        meta["status"] = "failed"
        write_meta(task_dir, meta)
        write_result(task_dir, -1)
        err_msg = f"Failed to start: {e}\n"
        for p in (output_task, output_log):
            with open(p, "w") as f:
                f.write(err_msg)
        append_history(meta, -1)
        return

    with lock:
        active_processes[task_id] = proc

    # Dual-write merged output to both tasks/ and logs/
    t_out = threading.Thread(target=pipe_to_files, args=(proc.stdout, [output_task, output_log]), daemon=True)
    t_out.start()

    # Poll loop with cancellation detection
    deadline = time.time() + timeout
    cancelled = False
    while proc.poll() is None:
        # Check cancellation
        current_meta = read_meta(task_dir)
        if current_meta and current_meta.get("status") == "cancelled":
            cancelled = True
            kill_process_group(proc)
            break
        # Check timeout
        if time.time() > deadline:
            kill_process_group(proc)
            break
        time.sleep(1)

    t_out.join(timeout=5)

    with lock:
        active_processes.pop(task_id, None)

    exit_code = proc.returncode
    if cancelled:
        meta["status"] = "cancelled"
        write_meta(task_dir, meta)
        write_result(task_dir, -15)
        append_history(meta, -15)
    else:
        meta["status"] = "done" if exit_code == 0 else "failed"
        write_meta(task_dir, meta)
        write_result(task_dir, exit_code)
        append_history(meta, exit_code)


def monitor_loop(
    node_id,
    monitor_file,
    cluster_id=None,
    session_id=None,
    advertise_address=None,
    gpu_slots=None,
):
    """Periodically collect system/GPU stats and write monitor.json."""
    while running:
        try:
            snapshot = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "node_id": node_id,
                "gpus": [],
                "system": {},
                "running_tasks": [],
                "idle_workload_running": idle_running(),
            }
            if cluster_id:
                snapshot.update({
                    "cluster_id": cluster_id,
                    "session_id": session_id,
                    "address": advertise_address,
                    "gpu_slots": gpu_slots or [],
                })

            # GPU info
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode == 0:
                    for line in result.stdout.strip().split("\n"):
                        if not line.strip():
                            continue
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 7:
                            snapshot["gpus"].append({
                                "index": int(parts[0]),
                                "uuid": parts[1],
                                "name": parts[2],
                                "memory_used_mb": int(parts[3]),
                                "memory_total_mb": int(parts[4]),
                                "utilization_pct": int(parts[5]),
                                "temperature_c": int(parts[6]),
                            })
            except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
                pass

            # System info
            try:
                load = os.getloadavg()
                snapshot["system"]["load_avg"] = list(load)
            except OSError:
                pass

            try:
                with open("/proc/meminfo") as f:
                    meminfo = {}
                    for line in f:
                        parts = line.split(":")
                        if len(parts) == 2:
                            key = parts[0].strip()
                            val = parts[1].strip().split()[0]
                            if key in ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached"):
                                meminfo[key + "_kb"] = int(val)
                    snapshot["system"]["memory"] = meminfo
            except (OSError, ValueError):
                pass

            # Running tasks
            with lock:
                snapshot["running_tasks"] = list(active_processes.keys())

            # Atomic write
            tmp = monitor_file.parent / f".monitor.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w") as f:
                json.dump(snapshot, f, indent=2)
            tmp.rename(monitor_file)

        except Exception:
            pass

        for _ in range(50):  # 5 seconds in 0.1s increments, checking running
            if not running:
                break
            time.sleep(0.1)


def accepts_task(meta, node_id, accept_untargeted):
    # Allocation-cluster tasks are exclusively scheduled by
    # ClusterCoordinator, never by a compatibility daemon.
    if meta.get("cluster_id") or meta.get("gpu_count"):
        return False
    target_node = meta.get("target_node")
    if target_node:
        return target_node == node_id
    return accept_untargeted


def get_pending_tasks(node_id, accept_untargeted):
    if not TASKS_DIR.exists():
        return []
    tasks = []
    for d in TASKS_DIR.iterdir():
        if not d.is_dir():
            continue
        meta = read_meta(d)
        if meta and meta.get("status") == "pending" and accepts_task(meta, node_id, accept_untargeted):
            tasks.append((d, meta))
    tasks.sort(key=lambda x: x[1].get("created_at", ""))
    return tasks


def parse_args():
    parser = argparse.ArgumentParser(description="GPU-Bridge daemon")
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--node-id", default=os.environ.get("GPU_BRIDGE_NODE_ID", "default"))
    parser.add_argument("--cluster-id", default=os.environ.get("GPU_BRIDGE_CLUSTER_ID"), help="Join a multi-node allocation")
    parser.add_argument("--coordinator", action="store_true", help="Schedule cluster tasks from this node")
    parser.add_argument("--advertise-address", default=os.environ.get("GPU_BRIDGE_ADVERTISE_ADDRESS"), help="Address other nodes use for distributed rendezvous")
    parser.add_argument("--master-port", type=int, default=int(os.environ.get("GPU_BRIDGE_MASTER_PORT", "29500")))
    parser.add_argument("--gpu-slots", default=os.environ.get("GPU_BRIDGE_GPU_SLOTS"), help="Comma-separated allocated GPU IDs; defaults to CUDA_VISIBLE_DEVICES")
    parser.add_argument("--node-ttl", type=int, default=30, help="Seconds before a cluster node is considered offline")
    parser.add_argument("--accept-untargeted", action="store_true", help="Also run tasks without target_node")
    parser.add_argument("--idle-command", default=os.environ.get("GPU_BRIDGE_IDLE_COMMAND"), help="Shell command to run while this node has no accepted tasks")
    parser.add_argument("--idle-gpu-burn", action="store_true", help="Use built-in PyTorch CUDA matmul loop as the idle command")
    parser.add_argument("--idle-workdir", default=str(BASE_DIR.parent), help="Working directory for idle command")
    parser.add_argument("--stop", action="store_true", help="Stop the daemon for this node id")
    return parser.parse_args()


def stop_daemon(node_id, pid_file=None):
    pid_file = pid_file or node_pid_file(node_id)
    if not pid_file.exists() and node_id == "default" and LEGACY_PID_FILE.exists():
        pid_file = LEGACY_PID_FILE
    if not pid_file.exists():
        print(f"No daemon PID file found for node {node_id}.")
        return
    pid = int(pid_file.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        print(f"Sent SIGTERM to daemon {node_id} (PID {pid}).")
    except ProcessLookupError:
        print(f"Daemon {node_id} (PID {pid}) not running.")
    pid_file.unlink(missing_ok=True)


def main():
    global running
    args = parse_args()
    node_id = validate_node_id(args.node_id)
    cluster_id = validate_node_id(args.cluster_id) if args.cluster_id else None
    if args.coordinator and not cluster_id:
        raise ValueError("--coordinator requires --cluster-id")
    if cluster_id and node_id == "default":
        raise ValueError("cluster mode requires a unique --node-id")
    accept_untargeted = args.accept_untargeted or node_id == "default"
    if cluster_id:
        cluster_paths = ClusterPaths(BASE_DIR, cluster_id)
        runtime_node_dir = cluster_paths.nodes / node_id
        pid_file = runtime_node_dir / "daemon.pid"
        monitor_file = runtime_node_dir / "monitor.json"
    else:
        pid_file = node_pid_file(node_id)
        monitor_file = node_monitor_file(node_id)

    if args.stop:
        stop_daemon(node_id, pid_file)
        return

    if cluster_id and monitor_file.exists():
        try:
            monitor_age = time.time() - monitor_file.stat().st_mtime
        except OSError:
            monitor_age = args.node_ttl + 1
        if monitor_age <= args.node_ttl:
            raise RuntimeError(
                f"node {node_id!r} already has a fresh heartbeat in cluster {cluster_id!r}"
            )

    idle_command = args.idle_command
    if args.idle_gpu_burn and not idle_command:
        idle_command = default_idle_gpu_command()

    signal.signal(signal.SIGTERM, sig_handler)
    signal.signal(signal.SIGINT, sig_handler)

    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()))

    print(
        f"Daemon started (node_id={node_id}, cluster_id={cluster_id or '-'}, PID {os.getpid()}, "
        f"max_workers={args.max_workers}, accept_untargeted={accept_untargeted}, "
        f"idle_command={'enabled' if idle_command else 'disabled'})"
    )

    session_id = uuid.uuid4().hex
    advertise_address = args.advertise_address or default_advertise_address()
    gpu_slots = discover_gpu_slots(args.gpu_slots) if cluster_id else None

    # Start monitor thread
    monitor_thread = threading.Thread(
        target=monitor_loop,
        args=(node_id, monitor_file, cluster_id, session_id, advertise_address, gpu_slots),
        daemon=True,
    )
    monitor_thread.start()

    workers = []
    cluster_agent = None
    coordinator = None
    shutdown_ack = None
    if cluster_id:
        allocation_id = os.environ.get("JOB_ID") or None
        node_count = os.environ.get("NODE_COUNT") if allocation_id else None
        cluster_agent = ClusterAgent(
            BASE_DIR,
            cluster_id,
            node_id,
            active_processes,
            lock,
            session_id,
        )
        if args.coordinator:
            coordinator = ClusterCoordinator(
                BASE_DIR,
                cluster_id,
                node_id,
                advertise_address,
                args.master_port,
                args.node_ttl,
                allocation_id=allocation_id,
                expected_nodes=int(node_count) if node_count else None,
            )
            allocation_id = coordinator.allocation_id

    try:
        while running:
            if cluster_id:
                shutdown_ack = cluster_agent.shutdown_ack_path(allocation_id)
                if shutdown_ack:
                    break
                cluster_agent.poll()
                if coordinator:
                    coordinator.poll()
                if cluster_agent.busy:
                    stop_idle_workload()
                elif idle_command:
                    start_idle_workload(idle_command, args.idle_workdir, node_id)
            else:
                # Clean finished threads
                workers = [t for t in workers if t.is_alive()]

                pending = get_pending_tasks(node_id, accept_untargeted)
                if workers or pending:
                    stop_idle_workload()
                elif idle_command:
                    start_idle_workload(idle_command, args.idle_workdir, node_id)

                if len(workers) < args.max_workers:
                    for task_dir, meta in pending:
                        if len(workers) >= args.max_workers:
                            break
                        t = threading.Thread(target=execute_task, args=(task_dir, meta, node_id), daemon=True)
                        t.start()
                        workers.append(t)

            time.sleep(POLL_INTERVAL)
    finally:
        running = False
        print("Daemon shutting down...")
        if cluster_agent:
            cluster_agent.stop()
        stop_idle_workload()
        with lock:
            for proc in active_processes.values():
                kill_process_group(proc)
        monitor_thread.join()
        pid_file.unlink(missing_ok=True)
        monitor_file.unlink(missing_ok=True)
        if shutdown_ack:
            atomic_write_json(shutdown_ack, {"session_id": session_id})
        print("Daemon stopped.")


if __name__ == "__main__":
    main()
