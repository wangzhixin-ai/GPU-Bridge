import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path


class ShutdownTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        source = Path(__file__).resolve().parents[1] / "gpu-bridge"
        for name in ("client.py", "daemon.py", "cluster_runtime.py", "start-yicloud.sh"):
            shutil.copy(source / name, self.base)
        self.cluster = self.base / "clusters" / "test"
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith("GPU_BRIDGE_") and k not in {"JOB_ID", "NODE_COUNT"}}
        self.env.update(CUDA_VISIBLE_DEVICES="0", GPU_BRIDGE_PYTHON=sys.executable)

    def client(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, self.base / "client.py", *args], capture_output=True,
            text=True, env=self.env, timeout=30, check=check,
        )

    def start(self, rank: int, job_id: str | None = None) -> subprocess.Popen:
        if job_id:
            env = dict(self.env, JOB_ID=job_id, NODE_RANK=str(rank), NODE_COUNT="2",
                       MASTER_ADDR="localhost", GPU_BRIDGE_CLUSTER_ID="test")
            command = ["bash", self.base / "start-yicloud.sh"]
        else:
            env = self.env
            command = [sys.executable, self.base / "daemon.py", "--cluster-id", "test",
                       "--node-id", f"node-{rank}"]
            if rank == 0:
                command.append("--coordinator")
        process = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL)

        def cleanup() -> None:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=20)

        self.addCleanup(cleanup)
        return process

    def wait_until(self, predicate: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 15
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("Timed out waiting for cluster state")
            time.sleep(0.05)

    def test_drain_before_yicloud_replicas_exit(self) -> None:
        coordinator = self.start(0, job_id="job-a")
        self.wait_until((self.cluster / "coordinator.json").is_file)
        task = self.client("run", 'while [ ! -e finish ]; do sleep 0.1; done',
                           "--workdir", str(self.base), "--cluster", "test", "--gpus", "1")
        active = self.base / "tasks" / task.stdout.split()[-1] / "meta.json"
        self.wait_until(lambda: json.loads(active.read_text())["status"] == "running")
        queued = self.client("run", "true", "--cluster", "test", "--gpus", "1")
        queued_meta = self.base / "tasks" / queued.stdout.split()[-1] / "meta.json"
        stop = ("shutdown", "--cluster", "test")
        timed_out = self.client(*stop, "--wait", "--timeout", "1", check=False)
        self.assertNotEqual(timed_out.returncode, 0)
        self.assertIn("request remains active", timed_out.stderr)
        rejected = self.client("run", "true", "--cluster", "test", "--gpus", "1", check=False)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("not submitted", rejected.stderr)
        self.client("run", "true", "--cluster", "different", "--gpus", "1")
        (self.base / "finish").touch()
        self.assertEqual(coordinator.wait(timeout=20), 0)
        for meta in (active, queued_meta):
            self.assertEqual(json.loads(meta.read_text())["status"], "done")
        # A late platform replica still belongs to the allocation and must exit.
        self.assertNotEqual(self.client(*stop, "--wait", "--timeout", "1", check=False).returncode, 0)
        worker = self.start(1, job_id="job-a")
        self.assertEqual(worker.wait(timeout=10), 0)
        self.assertIn("2 daemon(s)", self.client(*stop, "--wait").stdout)
        self.assertFalse(list(self.cluster.glob("nodes/*/daemon.pid")))
        self.assertFalse(list(self.cluster.glob("nodes/*/monitor.json")))

    def test_reuse_manual_cluster_name_with_new_daemon_sessions(self) -> None:
        for _ in range(2):
            worker = self.start(1)
            self.wait_until((self.cluster / "nodes/node-1/monitor.json").is_file)
            coordinator = self.start(0)

            def ready() -> bool:
                leader = self.cluster / "coordinator.json"
                return leader.exists() and json.loads(leader.read_text())["pid"] == coordinator.pid

            self.wait_until(ready)
            self.client("shutdown", "--cluster", "test", "--wait", "--timeout", "15")
            self.assertEqual(coordinator.wait(timeout=5), 0)
            self.assertEqual(worker.wait(timeout=5), 0)

    def test_request_from_inside_last_task(self) -> None:
        coordinator = self.start(0, job_id="job-a")
        worker = self.start(1, job_id="job-a")
        self.wait_until((self.cluster / "coordinator.json").is_file)
        shutdown = shlex.join([sys.executable, str(self.base / "client.py"), "shutdown"])
        # A synchronous wait from the task would make the task wait for itself.
        task = self.client("run", f"! {shutdown} --wait && {shutdown}", "--cluster", "test", "--gpus", "1")
        self.assertEqual(coordinator.wait(timeout=20), 0)
        self.assertEqual(worker.wait(timeout=10), 0)
        result = self.base / "tasks" / task.stdout.split()[-1] / "result.json"
        self.assertEqual(json.loads(result.read_text())["exit_code"], 0)

    def test_unknown_and_legacy_coordinators(self) -> None:
        stop = ("shutdown", "--cluster", "test")
        self.assertNotEqual(self.client(*stop, check=False).returncode, 0)
        self.assertFalse(self.cluster.exists())
        self.cluster.mkdir(parents=True)
        (self.cluster / "coordinator.json").write_text('{"node_id": "node-0"}')
        old = self.client(*stop, check=False)
        self.assertNotEqual(old.returncode, 0)
        self.assertIn("updated daemons", old.stderr)
        self.assertFalse((self.cluster / "shutdown").exists())
