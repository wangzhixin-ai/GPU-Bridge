#!/usr/bin/env python3
"""Shared-filesystem runtime for a multi-node GPU-Bridge allocation.

The external scheduler owns the machines and GPUs.  GPU-Bridge subdivides that
allocation, running at most one user job at a time per cluster.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


TERMINAL_STATES = {"done", "failed", "cancelled", "lost"}


def utc_timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def discover_gpu_slots(explicit=None):
    """Return the GPU identifiers that belong to the parent allocation.

    CUDA_VISIBLE_DEVICES is authoritative when present.  This matters when the
    bridge itself runs inside a scheduler allocation or container.
    """
    raw = explicit if explicit is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        raw = raw.strip()
        if not raw or raw in {"-1", "NoDevFiles"}:
            return []
        return [item.strip() for item in raw.split(",") if item.strip()]

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return []


def build_placement(nodes, gpu_count, launcher):
    """Select GPUs compactly and return per-node placements."""
    if gpu_count < 1:
        raise ValueError("gpu_count must be at least 1")
    nodes = sorted(nodes, key=lambda item: item["node_id"])

    if launcher == "single":
        for node in nodes:
            slots = node.get("gpu_slots", [])
            if len(slots) >= gpu_count:
                return [{
                    "node_id": node["node_id"],
                    "address": node["address"],
                    "session_id": node.get("session_id"),
                    "gpu_ids": slots[:gpu_count],
                    "rank_offset": 0,
                    "node_rank": 0,
                }]
        return None

    remaining = gpu_count
    rank_offset = 0
    placement = []
    for node in nodes:
        slots = node.get("gpu_slots", [])
        if not slots:
            continue
        selected = slots[:remaining]
        if selected:
            placement.append({
                "node_id": node["node_id"],
                "address": node["address"],
                "session_id": node.get("session_id"),
                "gpu_ids": selected,
                "rank_offset": rank_offset,
                "node_rank": len(placement),
            })
            remaining -= len(selected)
            rank_offset += len(selected)
        if remaining == 0:
            return placement
    return None


def terminate_processes(processes, grace_seconds=5):
    live = [proc for proc in processes if proc.poll() is None]
    for proc in live:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
    deadline = time.time() + grace_seconds
    while any(proc.poll() is None for proc in live) and time.time() < deadline:
        time.sleep(0.1)
    for proc in live:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
    for proc in live:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class ClusterPaths:
    def __init__(self, base_dir, cluster_id):
        self.base_dir = Path(base_dir)
        self.cluster_id = cluster_id
        self.root = self.base_dir / "clusters" / cluster_id
        self.assignments = self.root / "assignments"
        self.results = self.root / "results"
        self.nodes = self.root / "nodes"
        self.active = self.root / "active.json"
        self.active_lock = self.root / "active.lock"
        self.coordinator = self.root / "coordinator.json"
        self.tasks = self.base_dir / "tasks"
        self.logs = self.base_dir / "logs"

    def assignment(self, node_id, task_id, attempt_id):
        return self.assignments / node_id / f"{task_id}.{attempt_id}.json"

    def result(self, task_id, attempt_id, node_id):
        return self.results / task_id / attempt_id / f"{node_id}.json"

    def cancel_request(self, task_id):
        return self.tasks / task_id / "cancel.request"

    def abort_request(self, task_id, attempt_id):
        return self.tasks / task_id / f"abort.{attempt_id}.request"

    def shutdown_dir(self, allocation_id: str) -> Path:
        if not allocation_id or allocation_id in {".", ".."} or "/" in allocation_id or "\\" in allocation_id:
            raise ValueError("Invalid shutdown allocation ID")
        return self.root / "shutdown" / allocation_id

    @contextmanager
    def submission_lock(self) -> Iterator[None]:
        """Order task publication and shutdown requests from concurrent clients."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "submission.lock").open("a+b") as lock_file:
            # Lock the same first byte on shared mounts from POSIX and Windows.
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.lockf(lock_file, fcntl.LOCK_EX, 1)
            yield


class ClusterAgent:
    def __init__(
        self,
        base_dir,
        cluster_id,
        node_id,
        active_processes,
        process_lock,
        session_id=None,
    ):
        self.paths = ClusterPaths(base_dir, cluster_id)
        self.cluster_id = cluster_id
        self.node_id = node_id
        self.active_processes = active_processes
        self.process_lock = process_lock
        self.session_id = session_id
        self.thread = None
        self.shutdown_requested = False
        self.joined_allocation: str | None = None

    def shutdown_ack_path(self, allocation_id: str | None) -> Path | None:
        """Return where this daemon should acknowledge release after cleanup."""
        fixed_allocation = allocation_id is not None
        if not fixed_allocation:
            leader = read_json(self.paths.coordinator) or {}
            allocation_id = leader.get("allocation_id")
        if not allocation_id:
            return None
        control = self.paths.shutdown_dir(allocation_id)
        release = read_json(control / "release.json")
        if release is None:
            self.joined_allocation = allocation_id
            return None
        # Manual workers may start before a new coordinator reuses a cluster name.
        if (fixed_allocation or self.joined_allocation == allocation_id
                or (self.session_id and release["sessions"].get(self.node_id) == self.session_id)):
            return control / "stopped" / f"{self.node_id}.json"
        return None

    @property
    def busy(self):
        return bool(self.thread and self.thread.is_alive())

    def poll(self):
        if self.busy:
            return
        assignment_dir = self.paths.assignments / self.node_id
        if not assignment_dir.exists():
            return
        for assignment_path in sorted(assignment_dir.glob("*.json")):
            assignment = read_json(assignment_path)
            if not assignment:
                continue
            result_path = self.paths.result(
                assignment["task_id"], assignment["attempt_id"], self.node_id
            )
            if result_path.exists():
                continue
            result_path.parent.mkdir(parents=True, exist_ok=True)
            claim_path = result_path.with_suffix(".claim")
            try:
                claim_path.mkdir()
            except FileExistsError:
                continue
            self.thread = threading.Thread(
                target=self._execute,
                args=(assignment, result_path),
                daemon=True,
            )
            self.thread.start()
            return

    def stop(self):
        self.shutdown_requested = True
        if self.thread:
            self.thread.join()

    def _command_for(self, assignment):
        if assignment.get("task_type") == "python":
            script = self.paths.tasks / assignment["task_id"] / "script.py"
            import shlex
            import sys
            return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
        return assignment["command"]

    def _process_environments(self, assignment):
        placement = assignment["placement"]
        gpu_ids = placement["gpu_ids"]
        launcher = assignment["launcher"]
        base_env = os.environ.copy()
        base_env.update(assignment.get("env", {}))
        base_env.update({
            "MASTER_ADDR": assignment["master_addr"],
            "MASTER_PORT": str(assignment["master_port"]),
            "GPU_BRIDGE_CLUSTER_ID": self.cluster_id,
            "GPU_BRIDGE_TASK_ID": assignment["task_id"],
            "GPU_BRIDGE_NODE_RANK": str(placement["node_rank"]),
            "GPU_BRIDGE_NNODES": str(assignment["nnodes"]),
            "GPU_BRIDGE_WORLD_SIZE": str(assignment["gpu_count"]),
        })

        if launcher == "distributed":
            environments = []
            for local_rank, gpu_id in enumerate(gpu_ids):
                env = base_env.copy()
                env.update({
                    # Match torchrun semantics: every local process sees the
                    # same local allocation and selects its GPU by LOCAL_RANK.
                    "CUDA_VISIBLE_DEVICES": ",".join(str(item) for item in gpu_ids),
                    "WORLD_SIZE": str(assignment["gpu_count"]),
                    "RANK": str(placement["rank_offset"] + local_rank),
                    "LOCAL_RANK": str(local_rank),
                    "LOCAL_WORLD_SIZE": str(len(gpu_ids)),
                })
                environments.append((f"rank-{placement['rank_offset'] + local_rank}", env))
            return environments

        env = base_env.copy()
        process_world_size = 1 if launcher == "single" else assignment["nnodes"]
        process_rank = 0 if launcher == "single" else placement["node_rank"]
        env.update({
            "CUDA_VISIBLE_DEVICES": ",".join(str(item) for item in gpu_ids),
            "WORLD_SIZE": str(process_world_size),
            "RANK": str(process_rank),
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": str(len(gpu_ids)),
        })
        return [("process", env)]

    def _execute(self, assignment, result_path):
        task_id = assignment["task_id"]
        attempt_id = assignment["attempt_id"]
        started_at = utc_timestamp()
        atomic_write_json(result_path, {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "node_id": self.node_id,
            "status": "running",
            "started_at": started_at,
            "session_pid": os.getpid(),
            "session_id": self.session_id,
        })

        command = self._command_for(assignment)
        workdir = assignment.get("working_dir") or str(self.paths.base_dir.parent)
        log_dir = self.paths.logs / task_id / "nodes" / self.node_id
        log_dir.mkdir(parents=True, exist_ok=True)
        processes = []
        log_files = []
        exit_codes = {}
        launch_error = None

        try:
            for process_name, env in self._process_environments(assignment):
                log_path = log_dir / f"{process_name}.log"
                log_file = open(log_path, "ab")
                try:
                    proc = subprocess.Popen(
                        command,
                        shell=True,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        cwd=workdir,
                        env=env,
                        start_new_session=True,
                    )
                except Exception:
                    log_file.close()
                    raise
                processes.append((process_name, proc))
                log_files.append(log_file)
                with self.process_lock:
                    self.active_processes[f"{task_id}:{process_name}"] = proc
        except Exception as exc:
            launch_error = str(exc)
            terminate_processes([proc for _, proc in processes])

        deadline = time.time() + assignment.get("timeout", 300)
        cancelled = False
        timed_out = False
        failed_early = launch_error is not None
        while not failed_early and any(proc.poll() is None for _, proc in processes):
            cancelled = (
                self.shutdown_requested
                or self.paths.cancel_request(task_id).exists()
                or self.paths.abort_request(task_id, attempt_id).exists()
            )
            if cancelled:
                terminate_processes([proc for _, proc in processes])
                break
            if time.time() > deadline:
                timed_out = True
                terminate_processes([proc for _, proc in processes])
                break
            if any(proc.poll() not in (None, 0) for _, proc in processes):
                failed_early = True
                terminate_processes([proc for _, proc in processes])
                break
            time.sleep(0.5)

        for process_name, proc in processes:
            if proc.poll() is None:
                proc.wait()
            exit_codes[process_name] = proc.returncode
            with self.process_lock:
                self.active_processes.pop(f"{task_id}:{process_name}", None)
        for log_file in log_files:
            log_file.close()

        if cancelled:
            status = "cancelled"
        elif timed_out or launch_error or any(code != 0 for code in exit_codes.values()):
            status = "failed"
        else:
            status = "done"
        atomic_write_json(result_path, {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "node_id": self.node_id,
            "status": status,
            "started_at": started_at,
            "finished_at": utc_timestamp(),
            "exit_codes": exit_codes,
            "timed_out": timed_out,
            "error": launch_error,
            "session_id": self.session_id,
        })


class ClusterCoordinator:
    def __init__(
        self, base_dir, cluster_id, node_id, master_addr, master_port, node_ttl=30, *,
        allocation_id: str | None = None, expected_nodes: int | None = None,
    ):
        self.paths = ClusterPaths(base_dir, cluster_id)
        self.cluster_id = cluster_id
        self.node_id = node_id
        self.master_addr = master_addr
        self.master_port = master_port
        self.node_ttl = node_ttl
        self.allocation_id = allocation_id or uuid.uuid4().hex
        self.expected_nodes = expected_nodes
        self.shutdown_dir = self.paths.shutdown_dir(self.allocation_id)
        self.active = read_json(self.paths.active)

    def heartbeat(self):
        atomic_write_json(self.paths.coordinator, {
            "cluster_id": self.cluster_id,
            "node_id": self.node_id,
            "address": self.master_addr,
            "pid": os.getpid(),
            "allocation_id": self.allocation_id,
            "expected_nodes": self.expected_nodes,
            "heartbeat_at": utc_timestamp(),
        })

    def _online_nodes(self, *, include_empty: bool = False):
        nodes_dir = self.paths.nodes
        nodes = []
        if not nodes_dir.exists():
            return nodes
        now = time.time()
        for monitor_path in nodes_dir.glob("*/monitor.json"):
            try:
                if now - monitor_path.stat().st_mtime > self.node_ttl:
                    continue
            except OSError:
                continue
            node = read_json(monitor_path)
            if not node or node.get("cluster_id") != self.cluster_id:
                continue
            if not include_empty and not node.get("gpu_slots"):
                continue
            nodes.append(node)
        return nodes

    def _next_pending(self):
        if not self.paths.tasks.exists():
            return None, None
        candidates = []
        for task_dir in self.paths.tasks.iterdir():
            if not task_dir.is_dir():
                continue
            meta = read_json(task_dir / "meta.json")
            if not meta or meta.get("status") != "pending":
                continue
            if meta.get("cluster_id") != self.cluster_id or not meta.get("gpu_count"):
                continue
            candidates.append((task_dir, meta))
        candidates.sort(key=lambda item: (item[1].get("created_at", ""), item[1]["id"]))
        return candidates[0] if candidates else (None, None)

    def poll(self):
        self.heartbeat()
        if not self.active:
            self.active = read_json(self.paths.active)
        if self.active:
            self._poll_active()
        else:
            self._schedule_next()

    def _acquire_active_lock(self):
        self.paths.root.mkdir(parents=True, exist_ok=True)
        try:
            self.paths.active_lock.mkdir()
            return True
        except FileExistsError:
            # A recovered coordinator can finish an active attempt.  If no
            # active record ever appeared, reclaim an abandoned short-lived
            # scheduling lock after the node TTL.
            if self.paths.active.exists():
                return False
            try:
                stale = time.time() - self.paths.active_lock.stat().st_mtime > self.node_ttl
                if stale:
                    self.paths.active_lock.rmdir()
                    self.paths.active_lock.mkdir()
                    return True
            except (OSError, FileExistsError):
                pass
            return False

    def _release_active_lock(self):
        try:
            self.paths.active_lock.rmdir()
        except OSError:
            pass

    def _schedule_next(self):
        # Observe admission closing before scanning for the last accepted task.
        closing = (self.shutdown_dir / "requested").exists()
        task_dir, meta = self._next_pending()
        if not meta:
            if closing and not (self.shutdown_dir / "release.json").exists():
                sessions = {
                    node["node_id"]: node.get("session_id")
                    for node in self._online_nodes(include_empty=True)
                }
                atomic_write_json(self.shutdown_dir / "release.json", {"sessions": sessions})
            return
        if not self._acquire_active_lock():
            return
        if self.paths.cancel_request(meta["id"]).exists():
            finished_at = utc_timestamp()
            meta.update({"status": "cancelled", "finished_at": finished_at})
            atomic_write_json(task_dir / "meta.json", meta)
            atomic_write_json(task_dir / "result.json", {
                "exit_code": -15,
                "finished_at": finished_at,
                "node_results": [],
            })
            atomic_write_json(self.paths.logs / "history" / f"{meta['id']}.json", {
                **meta,
                "exit_code": -15,
                "node_results": [],
            })
            self._release_active_lock()
            return
        gpu_count = int(meta["gpu_count"])
        launcher = meta.get("launcher", "distributed")
        placement = build_placement(self._online_nodes(), gpu_count, launcher)
        if not placement:
            reason = f"waiting for {gpu_count} allocatable GPU(s)"
            if meta.get("scheduling_reason") != reason:
                meta["scheduling_reason"] = reason
                atomic_write_json(task_dir / "meta.json", meta)
            self._release_active_lock()
            return

        attempt_id = uuid.uuid4().hex[:12]
        active = {
            "task_id": meta["id"],
            "attempt_id": attempt_id,
            "gpu_count": gpu_count,
            "launcher": launcher,
            "placement": placement,
            "started_epoch": time.time(),
            "started_at": utc_timestamp(),
            "timeout": meta.get("timeout", 300),
            "abort_started": None,
        }
        meta.update({
            "status": "preparing",
            "attempt_id": attempt_id,
            "placement": placement,
            "started_at": active["started_at"],
        })
        meta.pop("scheduling_reason", None)
        atomic_write_json(task_dir / "meta.json", meta)
        atomic_write_json(self.paths.active, active)

        for node_placement in placement:
            assignment = {
                "task_id": meta["id"],
                "attempt_id": attempt_id,
                "task_type": meta.get("type", "shell"),
                "command": meta.get("command", ""),
                "working_dir": meta.get("working_dir"),
                "timeout": meta.get("timeout", 300),
                "env": meta.get("env", {}),
                "gpu_count": gpu_count,
                "launcher": launcher,
                "master_addr": self.master_addr,
                "master_port": self.master_port,
                "nnodes": len(placement),
                "placement": node_placement,
            }
            atomic_write_json(
                self.paths.assignment(node_placement["node_id"], meta["id"], attempt_id),
                assignment,
            )
        meta["status"] = "running"
        atomic_write_json(task_dir / "meta.json", meta)
        self.active = active

    def _poll_active(self):
        active = self.active
        task_id = active["task_id"]
        attempt_id = active["attempt_id"]
        task_dir = self.paths.tasks / task_id
        cancel_requested = self.paths.cancel_request(task_id).exists()
        started_epoch = active.get("started_epoch", time.time())
        timed_out = time.time() > started_epoch + active["timeout"]

        results = []
        for placement in active["placement"]:
            result = read_json(self.paths.result(task_id, attempt_id, placement["node_id"]))
            if result:
                results.append(result)

        failed = any(result.get("status") in {"failed", "lost"} for result in results)
        online_nodes = {node["node_id"]: node for node in self._online_nodes()}
        lost_nodes = [
            placement["node_id"]
            for placement in active["placement"]
            if placement["node_id"] not in online_nodes
            or (
                placement.get("session_id")
                and online_nodes[placement["node_id"]].get("session_id")
                != placement["session_id"]
            )
        ]
        failed = failed or bool(lost_nodes)
        if cancel_requested or timed_out or failed:
            abort_path = self.paths.abort_request(task_id, attempt_id)
            if not abort_path.exists():
                abort_path.write_text("cancelled\n" if cancel_requested else "aborted\n")
                active["abort_started"] = time.time()
                atomic_write_json(self.paths.active, active)

        all_terminal = (
            len(results) == len(active["placement"])
            and all(result.get("status") in TERMINAL_STATES for result in results)
        )
        abort_expired = active.get("abort_started") and time.time() - active["abort_started"] > 10
        if not all_terminal and not abort_expired:
            return

        if cancel_requested:
            status = "cancelled"
            exit_code = -15
        elif timed_out or failed or not all_terminal:
            status = "failed"
            exit_code = -1
        elif any(result.get("status") == "cancelled" for result in results):
            status = "failed"
            exit_code = -1
        else:
            status = "done"
            exit_code = 0

        meta = read_json(task_dir / "meta.json") or {"id": task_id}
        meta.update({"status": status, "finished_at": utc_timestamp()})
        atomic_write_json(task_dir / "meta.json", meta)
        atomic_write_json(task_dir / "result.json", {
            "exit_code": exit_code,
            "finished_at": meta["finished_at"],
            "node_results": results,
            "lost_nodes": lost_nodes,
        })
        history_dir = self.paths.logs / "history"
        atomic_write_json(history_dir / f"{task_id}.json", {
            **meta,
            "exit_code": exit_code,
            "node_results": results,
            "lost_nodes": lost_nodes,
        })
        try:
            self.paths.active.unlink()
        except FileNotFoundError:
            pass
        self._release_active_lock()
        self.active = None


def default_advertise_address():
    return socket.getfqdn()
