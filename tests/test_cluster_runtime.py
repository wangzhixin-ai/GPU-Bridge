import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "gpu-bridge"))

from cluster_runtime import (  # noqa: E402
    ClusterAgent,
    ClusterCoordinator,
    ClusterPaths,
    atomic_write_json,
    build_placement,
    discover_gpu_slots,
)
import client as bridge_client  # noqa: E402


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            {"node_id": "node-b", "address": "b", "gpu_slots": ["b0", "b1", "b2", "b3"]},
            {"node_id": "node-a", "address": "a", "gpu_slots": ["a0", "a1", "a2", "a3"]},
        ]

    def test_distributed_placement_is_compact_and_deterministic(self):
        placement = build_placement(self.nodes, 6, "distributed")
        self.assertEqual([item["node_id"] for item in placement], ["node-a", "node-b"])
        self.assertEqual(placement[0]["gpu_ids"], ["a0", "a1", "a2", "a3"])
        self.assertEqual(placement[1]["gpu_ids"], ["b0", "b1"])
        self.assertEqual(placement[1]["rank_offset"], 4)

    def test_single_launcher_must_fit_on_one_node(self):
        self.assertIsNone(build_placement(self.nodes, 5, "single"))
        placement = build_placement(self.nodes, 3, "single")
        self.assertEqual(len(placement), 1)
        self.assertEqual(placement[0]["gpu_ids"], ["a0", "a1", "a2"])

    def test_parent_visible_devices_are_authoritative(self):
        self.assertEqual(discover_gpu_slots("GPU-a, GPU-c"), ["GPU-a", "GPU-c"])
        self.assertEqual(discover_gpu_slots("-1"), [])

    def test_cluster_task_is_hidden_from_compatibility_daemons(self):
        meta = {}
        args = SimpleNamespace(
            gpus=9,
            cluster="allocation-1",
            launcher="distributed",
        )
        with mock.patch.dict(os.environ, {}, clear=True):
            bridge_client.add_cluster_request(meta, args)
        self.assertEqual(meta["target_node"], "cluster:allocation-1")
        self.assertFalse(meta["target_node"] == "default")


class ClusterIntegrationTests(unittest.TestCase):
    def _write_node(self, paths, node_id, slots):
        atomic_write_json(paths.nodes / node_id / "monitor.json", {
            "node_id": node_id,
            "cluster_id": paths.cluster_id,
            "address": "127.0.0.1",
            "gpu_slots": slots,
        })

    def _write_task(self, paths, task_id, command, gpu_count=1):
        task_dir = paths.tasks / task_id
        task_dir.mkdir(parents=True)
        atomic_write_json(task_dir / "meta.json", {
            "id": task_id,
            "type": "shell",
            "status": "pending",
            "created_at": f"2026-01-01T00:00:0{task_id[-1]}",
            "command": command,
            "working_dir": str(paths.base_dir.parent),
            "timeout": 10,
            "env": {},
            "gpu_count": gpu_count,
            "launcher": "distributed",
            "cluster_id": paths.cluster_id,
        })
        return task_dir

    def test_coordinator_only_schedules_one_task(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "gpu-bridge"
            base.mkdir()
            paths = ClusterPaths(base, "allocation-1")
            self._write_node(paths, "node-0", ["0", "1"])
            first = self._write_task(paths, "task-1", "true")
            second = self._write_task(paths, "task-2", "true")
            coordinator = ClusterCoordinator(
                base, "allocation-1", "node-0", "127.0.0.1", 29500, node_ttl=30
            )

            coordinator.poll()

            self.assertEqual(json.loads((first / "meta.json").read_text())["status"], "running")
            self.assertEqual(json.loads((second / "meta.json").read_text())["status"], "pending")

    def test_coordinator_runs_one_distributed_task_across_agents(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "gpu-bridge"
            base.mkdir()
            paths = ClusterPaths(base, "allocation-1")
            for node_id, address, slots in (
                ("node-0", "127.0.0.1", ["0", "1"]),
                ("node-1", "127.0.0.1", ["2", "3"]),
            ):
                atomic_write_json(paths.nodes / node_id / "monitor.json", {
                    "node_id": node_id,
                    "cluster_id": "allocation-1",
                    "address": address,
                    "gpu_slots": slots,
                })

            task_id = "task-1"
            task_dir = paths.tasks / task_id
            task_dir.mkdir(parents=True)
            atomic_write_json(task_dir / "meta.json", {
                "id": task_id,
                "type": "shell",
                "status": "pending",
                "created_at": "2026-01-01T00:00:00",
                "command": f"{sys.executable} -c \"import os; print(os.environ['RANK'])\"",
                "working_dir": temp_dir,
                "timeout": 10,
                "env": {},
                "gpu_count": 3,
                "launcher": "distributed",
                "cluster_id": "allocation-1",
            })

            active = {}
            process_lock = threading.Lock()
            agents = [
                ClusterAgent(base, "allocation-1", "node-0", active, process_lock),
                ClusterAgent(base, "allocation-1", "node-1", active, process_lock),
            ]
            coordinator = ClusterCoordinator(
                base, "allocation-1", "node-0", "127.0.0.1", 29500, node_ttl=30
            )

            deadline = time.time() + 10
            while time.time() < deadline:
                coordinator.poll()
                for agent in agents:
                    agent.poll()
                meta = json.loads((task_dir / "meta.json").read_text())
                if meta["status"] in {"done", "failed", "cancelled"}:
                    break
                time.sleep(0.05)

            self.assertEqual(meta["status"], "done")
            self.assertEqual(len(meta["placement"]), 2)
            logs = sorted((paths.logs / task_id / "nodes").glob("*/*.log"))
            self.assertEqual(len(logs), 3)
            self.assertEqual(sorted(path.read_text().strip() for path in logs), ["0", "1", "2"])

    def test_running_task_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "gpu-bridge"
            base.mkdir()
            paths = ClusterPaths(base, "allocation-1")
            self._write_node(paths, "node-0", ["0"])
            task_dir = self._write_task(
                paths,
                "task-1",
                f"{sys.executable} -c \"import time; time.sleep(30)\"",
            )
            active = {}
            process_lock = threading.Lock()
            agent = ClusterAgent(base, "allocation-1", "node-0", active, process_lock)
            coordinator = ClusterCoordinator(
                base, "allocation-1", "node-0", "127.0.0.1", 29500, node_ttl=30
            )

            coordinator.poll()
            agent.poll()
            deadline = time.time() + 3
            while not active and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(active)
            paths.cancel_request("task-1").write_text("cancel\n")

            deadline = time.time() + 8
            while time.time() < deadline:
                coordinator.poll()
                agent.poll()
                meta = json.loads((task_dir / "meta.json").read_text())
                if meta["status"] in {"done", "failed", "cancelled"}:
                    break
                time.sleep(0.05)
            self.assertEqual(meta["status"], "cancelled")


class YiCloudLauncherTests(unittest.TestCase):
    SCRIPT = REPO_ROOT / "gpu-bridge" / "start-yicloud.sh"

    def run_launcher(self, **overrides):
        import subprocess

        env = os.environ.copy()
        env.update({
            "JOB_ID": "j-test-123",
            "NODE_RANK": "0",
            "NODE_COUNT": "2",
            "MASTER_ADDR": "master.example",
            "GPU_BRIDGE_PYTHON": "/bin/echo",
        })
        env.update(overrides)
        return subprocess.run(
            ["bash", str(self.SCRIPT)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_rank_zero_becomes_coordinator(self):
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0)
        self.assertIn("--cluster-id j-test-123", result.stdout)
        self.assertIn("--node-id node-0", result.stdout)
        self.assertIn("--coordinator", result.stdout)
        self.assertIn("--advertise-address master.example", result.stdout)

    def test_nonzero_rank_becomes_agent(self):
        result = self.run_launcher(
            NODE_RANK="1",
            GPU_BRIDGE_ADVERTISE_ADDRESS="worker.example",
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("--node-id node-1", result.stdout)
        self.assertNotIn("--coordinator", result.stdout)
        self.assertIn("--advertise-address worker.example", result.stdout)

    def test_missing_platform_variable_fails_clearly(self):
        result = self.run_launcher(JOB_ID="")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("YiCloud did not provide JOB_ID", result.stderr)


if __name__ == "__main__":
    unittest.main()
