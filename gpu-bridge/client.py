#!/usr/bin/env python3
"""Client CLI for submitting and managing tasks via shared filesystem."""

import argparse
import json
import os
import shutil
import string
import random
import sys
import time
from pathlib import Path

from cluster_runtime import ClusterPaths, read_json

BASE_DIR = Path(__file__).resolve().parent
TASKS_DIR = BASE_DIR / "tasks"
LOGS_DIR = BASE_DIR / "logs"
NODES_DIR = BASE_DIR / "nodes"
MONITOR_FILE = BASE_DIR / "monitor.json"
DEFAULT_MONITOR_TTL = 60


def gen_task_id():
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    return time.strftime("%Y%m%d_%H%M%S") + "_" + suffix


def validate_node_id(node_id):
    if node_id and (any(c in node_id for c in "/\\") or node_id in (".", "..")):
        print("Error: node id must not contain path separators", file=sys.stderr)
        sys.exit(1)
    return node_id


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def add_cluster_request(meta, args):
    if args.gpus is None:
        return
    if meta.get("target_node"):
        print("Error: --target cannot be combined with --gpus; use --cluster", file=sys.stderr)
        sys.exit(1)
    cluster_id = validate_node_id(args.cluster or os.environ.get("GPU_BRIDGE_CLUSTER_ID") or "default")
    meta.update({
        "gpu_count": args.gpus,
        "launcher": args.launcher,
        "cluster_id": cluster_id,
        # A currently running compatibility daemon only understands
        # target_node.  Give cluster tasks a destination it can never own so
        # it cannot race the cluster coordinator during rolling upgrades.
        "target_node": f"cluster:{cluster_id}",
    })


def add_target(meta, target):
    target = validate_node_id(target or os.environ.get("GPU_BRIDGE_TARGET_NODE"))
    if target:
        meta["target_node"] = target


def monitor_age_seconds(path):
    try:
        return max(0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def annotate_monitor(data, ttl, path):
    # Use shared-file mtime for heartbeat age. Node-local timestamps may use different timezones.
    age = monitor_age_seconds(path)
    data["age_seconds"] = None if age is None else round(age, 1)
    data["online"] = age is not None and age <= ttl
    return data


def create_task(meta, script_content=None, files_to_sync=None):
    if meta.get("cluster_id"):
        paths = ClusterPaths(BASE_DIR, meta["cluster_id"])
        with paths.submission_lock():
            leader = read_json(paths.coordinator) or {}
            allocation_id = leader.get("allocation_id")
            if allocation_id and (paths.shutdown_dir(allocation_id) / "requested").exists():
                raise SystemExit(f"Cluster {paths.cluster_id} is shutting down. Task not submitted.")
            return _write_task(meta, script_content, files_to_sync)
    return _write_task(meta, script_content, files_to_sync)


def _write_task(meta, script_content, files_to_sync):
    task_id = meta["id"]
    task_dir = TASKS_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    if script_content is not None:
        (task_dir / "script.py").write_text(script_content)

    if files_to_sync:
        files_dir = task_dir / "files"
        files_dir.mkdir(exist_ok=True)
        for src in files_to_sync:
            src_path = Path(src)
            if src_path.is_dir():
                shutil.copytree(str(src_path), str(files_dir / src_path.name), dirs_exist_ok=True)
            else:
                shutil.copy2(str(src_path), str(files_dir / src_path.name))

    tmp = task_dir / "meta.json.tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    tmp.rename(task_dir / "meta.json")

    return task_id


def read_meta(task_id):
    meta_path = TASKS_DIR / task_id / "meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path) as f:
        return json.load(f)


def write_meta(task_id, meta):
    task_dir = TASKS_DIR / task_id
    tmp = task_dir / "meta.json.tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    tmp.rename(task_dir / "meta.json")


def find_log_dir(task_id):
    """Find log directory: prefer tasks/, fallback to logs/."""
    task_dir = TASKS_DIR / task_id
    if task_dir.exists():
        return task_dir
    log_dir = LOGS_DIR / task_id
    if log_dir.exists():
        return log_dir
    return None


def cmd_run(args):
    task_id = gen_task_id()
    meta = {
        "id": task_id,
        "type": "shell",
        "status": "pending",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": args.command,
        "working_dir": args.workdir or str(BASE_DIR.parent),
        "timeout": args.timeout,
        "env": {},
    }
    add_target(meta, args.target)
    add_cluster_request(meta, args)
    create_task(meta)
    print(f"Task submitted: {task_id}")
    if args.follow:
        do_follow(task_id)


def cmd_run_script(args):
    script_path = Path(args.script)
    if not script_path.exists():
        print(f"Error: {args.script} not found", file=sys.stderr)
        sys.exit(1)
    task_id = gen_task_id()
    meta = {
        "id": task_id,
        "type": "python",
        "status": "pending",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": script_path.name,
        "working_dir": args.workdir or str(BASE_DIR.parent),
        "timeout": args.timeout,
        "env": {},
    }
    add_target(meta, args.target)
    add_cluster_request(meta, args)
    create_task(meta, script_content=script_path.read_text())
    print(f"Task submitted: {task_id}")
    if args.follow:
        do_follow(task_id)


def cmd_sync(args):
    sources = args.sources
    target = args.target
    task_id = gen_task_id()
    meta = {
        "id": task_id,
        "type": "file_sync",
        "status": "pending",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": target,
        "working_dir": str(BASE_DIR.parent),
        "timeout": 60,
        "env": {},
    }
    add_target(meta, args.target_node)
    create_task(meta, files_to_sync=sources)
    print(f"Task submitted: {task_id}")


def cmd_status(args):
    meta = read_meta(args.task_id)
    if not meta:
        print(f"Task {args.task_id} not found", file=sys.stderr)
        sys.exit(1)
    print(f"ID:      {meta['id']}")
    print(f"Type:    {meta['type']}")
    print(f"Status:  {meta['status']}")
    print(f"Target:  {meta.get('target_node', '-')}")
    print(f"Worker:  {meta.get('worker_node', '-')}")
    if meta.get("gpu_count"):
        print(f"Cluster: {meta.get('cluster_id', '-')}")
        print(f"GPUs:    {meta['gpu_count']}")
        print(f"Launcher: {meta.get('launcher', 'distributed')}")
    print(f"Created: {meta['created_at']}")
    print(f"Command: {meta.get('command', 'N/A')}")
    result_path = TASKS_DIR / args.task_id / "result.json"
    if result_path.exists():
        with open(result_path) as f:
            result = json.load(f)
        print(f"Exit:    {result['exit_code']}")
        print(f"Finished:{result['finished_at']}")


def do_follow(task_id):
    task_dir = TASKS_DIR / task_id
    output_path = task_dir / "output.log"
    positions = {}

    def stream_available_logs():
        paths = []
        if output_path.exists():
            paths.append(output_path)
        cluster_log_root = LOGS_DIR / task_id / "nodes"
        if cluster_log_root.exists():
            paths.extend(sorted(cluster_log_root.glob("*/*.log")))
        for path in paths:
            pos = positions.get(path, 0)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size <= pos:
                continue
            with open(path, "r", errors="replace") as f:
                f.seek(pos)
                data = f.read()
                positions[path] = f.tell()
            if data:
                if path != output_path:
                    relative = path.relative_to(LOGS_DIR / task_id)
                    print(f"\n--- {relative} ---")
                sys.stdout.write(data)
                sys.stdout.flush()

    while True:
        stream_available_logs()

        meta = read_meta(task_id)
        if meta and meta["status"] in ("done", "failed", "cancelled"):
            time.sleep(0.2)
            stream_available_logs()
            result_path = task_dir / "result.json"
            if result_path.exists():
                with open(result_path) as f:
                    result = json.load(f)
                print(f"\n--- Task {meta['status']} (exit code: {result['exit_code']}) ---")
            else:
                print(f"\n--- Task {meta['status']} ---")
            break

        time.sleep(0.5)


def cmd_logs(args):
    log_dir = find_log_dir(args.task_id)
    if not log_dir:
        print(f"Task {args.task_id} not found", file=sys.stderr)
        sys.exit(1)

    if args.follow:
        do_follow(args.task_id)
        return

    output_path = log_dir / "output.log"
    if output_path.exists():
        print(output_path.read_text(), end="")
    else:
        # Fallback: try legacy stdout.log + stderr.log
        stdout_path = log_dir / "stdout.log"
        stderr_path = log_dir / "stderr.log"
        if stdout_path.exists():
            print(stdout_path.read_text(), end="")
        if stderr_path.exists():
            print(stderr_path.read_text(), end="")
        cluster_log_root = LOGS_DIR / args.task_id / "nodes"
        if cluster_log_root.exists():
            for path in sorted(cluster_log_root.glob("*/*.log")):
                print(f"\n--- {path.relative_to(LOGS_DIR / args.task_id)} ---")
                print(path.read_text(errors="replace"), end="")


def cmd_list(args):
    if not TASKS_DIR.exists():
        print("No tasks.")
        return
    tasks = []
    for d in sorted(TASKS_DIR.iterdir()):
        if not d.is_dir():
            continue
        meta = read_meta(d.name)
        if not meta:
            continue
        if args.status and meta["status"] != args.status:
            continue
        if args.target and meta.get("target_node") != args.target:
            continue
        if args.cluster and meta.get("cluster_id") != args.cluster:
            continue
        tasks.append(meta)

    if not tasks:
        print("No tasks found.")
        return

    fmt = "{:<28} {:<10} {:<10} {:<18} {:<5} {}"
    print(fmt.format("ID", "TYPE", "STATUS", "DESTINATION", "GPUS", "COMMAND"))
    print("-" * 110)
    for m in tasks:
        cmd = m.get("command", "")
        if len(cmd) > 30:
            cmd = cmd[:27] + "..."
        destination = m.get("cluster_id") or m.get("target_node", "-")
        print(fmt.format(m["id"], m["type"], m["status"], destination, m.get("gpu_count", "-"), cmd))


def cmd_cancel(args):
    meta = read_meta(args.task_id)
    if not meta:
        print(f"Task {args.task_id} not found", file=sys.stderr)
        sys.exit(1)
    if meta["status"] in ("done", "failed", "cancelled"):
        print(f"Task already {meta['status']}")
        return
    if meta.get("gpu_count"):
        request_path = TASKS_DIR / args.task_id / "cancel.request"
        request_path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        print(f"Cancellation requested for task {args.task_id}.")
    else:
        meta["status"] = "cancelled"
        write_meta(args.task_id, meta)
        print(f"Task {args.task_id} cancelled.")

    if args.wait:
        print("Waiting for task to finish...")
        while True:
            meta = read_meta(args.task_id)
            if not meta:
                break
            result_path = TASKS_DIR / args.task_id / "result.json"
            if meta["status"] in ("done", "failed", "cancelled") and result_path.exists():
                with open(result_path) as f:
                    result = json.load(f)
                print(f"Task terminated (exit code: {result['exit_code']})")
                break
            time.sleep(0.5)


def cmd_shutdown(args: argparse.Namespace) -> None:
    cluster_id = validate_node_id(args.cluster)
    if not cluster_id:
        raise SystemExit("Specify --cluster or set GPU_BRIDGE_CLUSTER_ID.")
    in_target_task = os.environ.get("GPU_BRIDGE_TASK_ID") and os.environ.get("GPU_BRIDGE_CLUSTER_ID") == cluster_id
    if args.wait and in_target_task:
        raise SystemExit("This task belongs to the cluster being drained. Run shutdown without --wait, then exit.")
    paths = ClusterPaths(BASE_DIR, cluster_id)
    if not paths.coordinator.is_file():
        raise SystemExit(f"No coordinator found for cluster {cluster_id}.")
    with paths.submission_lock():
        leader = read_json(paths.coordinator) or {}
        if not leader.get("allocation_id"):
            raise SystemExit("Coordinator does not advertise shutdown support. Start the allocation with updated daemons.")
        control = paths.shutdown_dir(leader["allocation_id"])
        requested = control / "requested"
        if not requested.exists():
            age = monitor_age_seconds(paths.nodes / leader["node_id"] / "monitor.json")
            leader_age = monitor_age_seconds(paths.coordinator)
            if all(value is None or value > DEFAULT_MONITOR_TTL for value in (age, leader_age)):
                raise SystemExit(f"No recent coordinator heartbeat for cluster {cluster_id}.")
            control.mkdir(parents=True, exist_ok=True)
            requested.touch()
    print(f"Shutdown requested for cluster {cluster_id}. Accepted tasks will drain.", flush=True)
    if not args.wait:
        return

    deadline = time.monotonic() + args.timeout
    while True:
        release = read_json(control / "release.json")
        if release:
            stopped = {path.stem for path in (control / "stopped").glob("*.json")}
            expected_nodes = leader.get("expected_nodes")
            known_nodes = set(release["sessions"]) | {leader["node_id"]}
            if known_nodes <= stopped and len(stopped) >= (expected_nodes or 0):
                print(f"Cluster {cluster_id}: {len(stopped)} daemon(s) acknowledged shutdown.")
                return
        if time.monotonic() >= deadline:
            raise SystemExit(f"Timed out waiting for cluster {cluster_id} to shut down. The request remains active.")
        time.sleep(0.5)


def cmd_clean(args):
    if not TASKS_DIR.exists():
        return
    removed = 0
    for d in list(TASKS_DIR.iterdir()):
        if not d.is_dir():
            continue
        meta = read_meta(d.name)
        if not meta:
            continue
        terminal = meta["status"] in ("done", "failed", "cancelled")
        pending = meta["status"] == "pending"
        if terminal or (args.all and pending):
            shutil.rmtree(d)
            removed += 1
    print(f"Removed {removed} task(s).")


def cmd_monitor(args):
    def monitor_paths():
        if args.cluster:
            cluster_nodes = BASE_DIR / "clusters" / validate_node_id(args.cluster) / "nodes"
            if args.node:
                return [cluster_nodes / validate_node_id(args.node) / "monitor.json"]
            return sorted(cluster_nodes.glob("*/monitor.json")) if cluster_nodes.exists() else []
        if args.all:
            node_paths = []
            if NODES_DIR.exists():
                node_paths = sorted(NODES_DIR.glob("*/monitor.json"))
            if node_paths:
                return node_paths
            if MONITOR_FILE.exists():
                return [MONITOR_FILE]
            return []
        if args.node:
            return [NODES_DIR / validate_node_id(args.node) / "monitor.json"]
        if MONITOR_FILE.exists():
            return [MONITOR_FILE]
        default_monitor = NODES_DIR / "default" / "monitor.json"
        if default_monitor.exists():
            return [default_monitor]
        if NODES_DIR.exists():
            return sorted(NODES_DIR.glob("*/monitor.json"))
        return [MONITOR_FILE]

    def read_monitor(path):
        if not path.exists():
            return None
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return None
        return annotate_monitor(data, args.ttl, path)

    def print_one_monitor(path):
        data = read_monitor(path)
        if data is None:
            if args.node:
                print("No monitor data available. Is the daemon running?", file=sys.stderr)
            return False
        if not data["online"] and not args.include_stale:
            return False

        if args.json:
            print(json.dumps(data, indent=2))
            return True

        node_id = data.get("node_id")
        title = f"GPU Status: {node_id}" if node_id else "GPU Status"
        state = "ONLINE" if data["online"] else f"STALE age={data['age_seconds']}s"
        print(f"=== {title} [{state}] ({data.get('timestamp', 'N/A')}) ===\n")

        # GPUs
        gpus = data.get("gpus", [])
        if gpus:
            fmt = "  GPU {index}: {name}  Mem: {memory_used_mb}/{memory_total_mb} MB  Util: {utilization_pct}%  Temp: {temperature_c}C"
            for g in gpus:
                print(fmt.format(**g))
        else:
            print("  No GPU data")

        # System
        sys_info = data.get("system", {})
        load = sys_info.get("load_avg")
        if load:
            print(f"\n  Load: {load[0]:.1f} {load[1]:.1f} {load[2]:.1f}")
        mem = sys_info.get("memory", {})
        if mem:
            total = mem.get("MemTotal_kb", 0)
            avail = mem.get("MemAvailable_kb", 0)
            used = total - avail
            print(f"  Memory: {used // 1024} / {total // 1024} MB")

        # Running tasks
        tasks = data.get("running_tasks", [])
        if tasks:
            print(f"\n  Running tasks: {', '.join(tasks)}")
        else:
            print(f"\n  No running tasks")

        idle_state = "running" if data.get("idle_workload_running") else "stopped"
        print(f"  Idle workload: {idle_state}")

        print()
        return True

    def print_monitor():
        paths = monitor_paths()
        printed = False
        for path in paths:
            printed = print_one_monitor(path) or printed
        if not printed and args.node:
            print("No online monitor data available. Is the daemon running?", file=sys.stderr)
        return printed

    if args.follow:
        try:
            while True:
                os.system("clear" if os.name != "nt" else "cls")
                print_monitor()
                time.sleep(5)
        except KeyboardInterrupt:
            pass
    else:
        print_monitor()


def cmd_history(args):
    history_path = LOGS_DIR / "history.jsonl"
    records = []
    if history_path.exists():
        with open(history_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    cluster_history_dir = LOGS_DIR / "history"
    if cluster_history_dir.exists():
        for path in sorted(cluster_history_dir.glob("*.json")):
            try:
                with open(path) as f:
                    records.append(json.load(f))
            except (OSError, json.JSONDecodeError):
                continue

    if args.status:
        records = [r for r in records if r.get("status") == args.status]
    if args.target:
        records = [r for r in records if r.get("target_node") == args.target]
    if args.cluster:
        records = [r for r in records if r.get("cluster_id") == args.cluster]

    records.sort(key=lambda record: record.get("finished_at", ""))

    if args.last:
        records = records[-args.last:]

    if not records:
        print("No matching records.")
        return

    if args.json:
        for r in records:
            print(json.dumps(r))
        return

    fmt = "{:<28} {:<10} {:<10} {:<6} {:<14} {}"
    print(fmt.format("ID", "TYPE", "STATUS", "EXIT", "TARGET", "COMMAND"))
    print("-" * 100)
    for r in records:
        cmd = r.get("command", "")
        if len(cmd) > 30:
            cmd = cmd[:27] + "..."
        print(fmt.format(
            r.get("id", ""),
            r.get("type", ""),
            r.get("status", ""),
            str(r.get("exit_code", "")),
            r.get("target_node", "-"),
            cmd,
        ))


def cmd_wait(args):
    if args.all:
        print("Waiting for all running/pending tasks...")
        while True:
            if not TASKS_DIR.exists():
                break
            active = False
            for d in TASKS_DIR.iterdir():
                if not d.is_dir():
                    continue
                meta = read_meta(d.name)
                if meta and meta["status"] in ("pending", "running"):
                    active = True
                    break
            if not active:
                print("All tasks completed.")
                break
            time.sleep(1)
    else:
        task_ids = args.task_ids
        if not task_ids:
            print("Specify task IDs or --all", file=sys.stderr)
            sys.exit(1)
        print(f"Waiting for {len(task_ids)} task(s)...")
        remaining = set(task_ids)
        while remaining:
            for tid in list(remaining):
                meta = read_meta(tid)
                if not meta or meta["status"] in ("done", "failed", "cancelled"):
                    remaining.discard(tid)
                    status = meta["status"] if meta else "not found"
                    print(f"  {tid}: {status}")
            if remaining:
                time.sleep(1)
        print("All specified tasks completed.")


def main():
    parser = argparse.ArgumentParser(description="Remote execution client")
    sub = parser.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="Run a shell command")
    p_run.add_argument("command", help="Shell command to execute")
    p_run.add_argument("--workdir", "-w", default=None)
    p_run.add_argument("--timeout", "-t", type=int, default=300)
    p_run.add_argument("--target", "-N", default=None, help="Target daemon node id")
    p_run.add_argument("--gpus", type=positive_int, default=None, help="GPUs requested from a cluster allocation")
    p_run.add_argument("--cluster", default=None, help="GPU-Bridge cluster id (default: GPU_BRIDGE_CLUSTER_ID or default)")
    p_run.add_argument("--launcher", choices=("single", "distributed", "per-node"), default="distributed")
    p_run.add_argument("--follow", "-f", action="store_true", help="Follow output")
    p_run.add_argument("--parallel", "-p", action="store_true", help="Hint: parallel submission (no auto-follow)")
    p_run.set_defaults(func=cmd_run)

    p_script = sub.add_parser("run-script", help="Run a Python script")
    p_script.add_argument("script", help="Path to Python script")
    p_script.add_argument("--workdir", "-w", default=None)
    p_script.add_argument("--timeout", "-t", type=int, default=300)
    p_script.add_argument("--target", "-N", default=None, help="Target daemon node id")
    p_script.add_argument("--gpus", type=positive_int, default=None, help="GPUs requested from a cluster allocation")
    p_script.add_argument("--cluster", default=None, help="GPU-Bridge cluster id")
    p_script.add_argument("--launcher", choices=("single", "distributed", "per-node"), default="distributed")
    p_script.add_argument("--follow", "-f", action="store_true", help="Follow output")
    p_script.add_argument("--parallel", "-p", action="store_true", help="Hint: parallel submission (no auto-follow)")
    p_script.set_defaults(func=cmd_run_script)

    p_sync = sub.add_parser("sync", help="Sync files to target path")
    p_sync.add_argument("sources", nargs="+", help="Source files/dirs")
    p_sync.add_argument("target", help="Target directory on remote machine")
    p_sync.add_argument("--target-node", "-N", default=None, help="Target daemon node id")
    p_sync.set_defaults(func=cmd_sync)

    p_status = sub.add_parser("status", help="Check task status")
    p_status.add_argument("task_id")
    p_status.set_defaults(func=cmd_status)

    p_logs = sub.add_parser("logs", help="View task output")
    p_logs.add_argument("task_id")
    p_logs.add_argument("--follow", "-f", action="store_true")
    p_logs.set_defaults(func=cmd_logs)

    p_list = sub.add_parser("list", help="List tasks")
    p_list.add_argument("--status", "-s", default=None)
    p_list.add_argument("--target", "-N", default=None, help="Filter by target daemon node id")
    p_list.add_argument("--cluster", default=None, help="Filter by GPU-Bridge cluster id")
    p_list.set_defaults(func=cmd_list)

    p_cancel = sub.add_parser("cancel", help="Cancel a task")
    p_cancel.add_argument("task_id")
    p_cancel.add_argument("--wait", action="store_true", help="Wait for task to fully terminate")
    p_cancel.set_defaults(func=cmd_cancel)

    p_shutdown = sub.add_parser("shutdown", help="Drain and stop an allocation cluster")
    p_shutdown.add_argument("--cluster", default=os.environ.get("GPU_BRIDGE_CLUSTER_ID"),
                            help="Exact cluster ID (default: GPU_BRIDGE_CLUSTER_ID)")
    p_shutdown.add_argument("--wait", action="store_true", help="Wait for daemon shutdown acknowledgements")
    p_shutdown.add_argument("--timeout", type=positive_int, default=120, help="Maximum wait in seconds (default: 120)")
    p_shutdown.set_defaults(func=cmd_shutdown)

    p_clean = sub.add_parser("clean", help="Remove completed tasks (tasks/ only, logs/ preserved)")
    p_clean.add_argument("--all", "-a", action="store_true")
    p_clean.set_defaults(func=cmd_clean)

    p_monitor = sub.add_parser("monitor", help="Show machine status")
    p_monitor.add_argument("--node", "-N", default=None, help="Show one daemon node")
    p_monitor.add_argument("--cluster", default=None, help="Show nodes in a GPU-Bridge cluster")
    p_monitor.add_argument("--all", "-a", action="store_true", help="Show all daemon nodes")
    p_monitor.add_argument("--include-stale", action="store_true", help="Include stale/offline node monitors")
    p_monitor.add_argument("--ttl", type=int, default=DEFAULT_MONITOR_TTL, help="Online TTL in seconds")
    p_monitor.add_argument("--follow", "-f", action="store_true", help="Refresh every 5 seconds")
    p_monitor.add_argument("--json", action="store_true", help="Output raw JSON")
    p_monitor.set_defaults(func=cmd_monitor)

    p_history = sub.add_parser("history", help="View task execution history")
    p_history.add_argument("--last", "-n", type=int, default=None, help="Show last N entries")
    p_history.add_argument("--status", "-s", default=None, help="Filter by status")
    p_history.add_argument("--target", "-N", default=None, help="Filter by target daemon node id")
    p_history.add_argument("--cluster", default=None, help="Filter by GPU-Bridge cluster id")
    p_history.add_argument("--json", action="store_true", help="Output as JSON lines")
    p_history.set_defaults(func=cmd_history)

    p_wait = sub.add_parser("wait", help="Wait for tasks to complete")
    p_wait.add_argument("task_ids", nargs="*", help="Task IDs to wait for")
    p_wait.add_argument("--all", "-a", action="store_true", help="Wait for all running/pending tasks")
    p_wait.set_defaults(func=cmd_wait)

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
