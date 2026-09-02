# GPU-Bridge Skill

Execute commands and scripts on a remote GPU server via shared filesystem.

TRIGGER: User asks to run commands, scripts, or training jobs on a remote GPU server. Or user mentions "gpu-bridge", "GPU-Bridge", "submit task".

## How it works

This skill uses a client-server architecture over a shared filesystem (NFS):
- **server (daemon.py)** runs on the GPU server, polling `gpu-bridge/tasks/` for work
- **client (client.py)** runs on any machine with filesystem access, submitting tasks

The server must be started on the GPU machine before use.

## Commands

All commands: `python gpu-bridge/client.py <subcommand> [args]`

| Command | Usage | Description |
|---------|-------|-------------|
| `run` | `run "<cmd>" [-f] [-p] [-w dir] [-t sec] [-N node] [--gpus N --cluster id]` | Execute shell command |
| `run-script` | `run-script <file.py> [-f] [-p] [-w dir] [-t sec] [-N node] [--gpus N --cluster id]` | Execute Python script |
| `sync` | `sync <src...> <target> [-N node]` | Copy files to remote server |
| `status` | `status <task_id>` | Show task details |
| `logs` | `logs <task_id> [-f]` | View task output |
| `list` | `list [-s status] [-N node]` | List tasks |
| `cancel` | `cancel <task_id> [--wait]` | Cancel a task |
| `clean` | `clean [-a]` | Remove finished tasks from tasks/ |
| `monitor` | `monitor [-N node] [--all] [--include-stale] [--ttl sec] [-f] [--json]` | Show GPU/system status |
| `history` | `history [-n N] [-s status] [-N node] [--json]` | View execution history |
| `wait` | `wait <id...>` or `wait --all` | Wait for tasks to finish |

## Flags

- `-f / --follow`: Stream output in real-time
- `-p / --parallel`: Parallel submission hint (don't auto-follow)
- `-t / --timeout`: Timeout in seconds (default: 300)
- `-w / --workdir`: Working directory on remote server
- `-N / --target`: Target daemon node id for `run`/`run-script`; `--target-node` for `sync`; node filter for `list`/`history`/`monitor`
- `--gpus N --cluster ID`: Request GPUs from a multi-node allocation cluster
- `--launcher distributed|single|per-node`: Select cluster process launch semantics

## Allocation clusters

An allocation cluster reserves GPUs across one or more machines and runs at most one user task at a time. Start one coordinator and one agent per node (the coordinator is also an agent):

```bash
python gpu-bridge/daemon.py --cluster-id=alloc-123 --node-id=node-0 --coordinator --advertise-address=node-0
python gpu-bridge/daemon.py --cluster-id=alloc-123 --node-id=node-1 --advertise-address=node-1
python gpu-bridge/client.py run "python train.py" --cluster alloc-123 --gpus 16 --launcher distributed -f
```

The daemon treats its inherited `CUDA_VISIBLE_DEVICES` as the allocation boundary. In `distributed` mode it starts one process per selected GPU and provides the standard distributed rank environment variables. Use `single` only when all requested GPUs fit on one node; use `per-node` for commands that launch their own local workers.

For a YiCloud distributed Job, run the same wrapper on every replica:

```bash
bash <GPU-Bridge-mount>/gpu-bridge/start-yicloud.sh
```

The wrapper consumes YiCloud's `JOB_ID`, `NODE_RANK`, `NODE_COUNT`, and `MASTER_ADDR`; rank 0 becomes the coordinator and all other ranks become agents. It resolves `daemon.py` relative to the wrapper, so `GPU_BRIDGE_DIR` is not required.

## Idle workload

Daemon can optionally run GPU utilization work while idle:

```bash
python gpu-bridge/daemon.py --node-id=dmodel --max-workers=4 --idle-gpu-burn
python gpu-bridge/daemon.py --node-id=siirl --max-workers=4 --idle-command "python3 /path/to/idle_gpu.py"
```

When a real task is submitted to that node, the daemon stops the idle workload before running the task, then restarts it after the node becomes idle again. Check `monitor --all` for `Idle workload: running/stopped`; logs are in `gpu-bridge/nodes/<node_id>/idle.log`.

## Multi-node routing

Use unique daemon node ids when multiple GPU machines share one queue. Put routing labels directly in the node id, including device and runtime/image labels, so agents can choose by matching labels in the id.

Recommended node id shape: `<machine>-<device>-<runtime>`, for example `gpu-a-h200-megatron` or `gpu-b-h100-vllm`.

```bash
python gpu-bridge/daemon.py --node-id=gpu-a-h200-megatron --max-workers=4
python gpu-bridge/daemon.py --node-id=gpu-b-h100-vllm --max-workers=4
python gpu-bridge/client.py run "bash exp_a.sh" --target gpu-a-h200-megatron -p
python gpu-bridge/client.py run "bash exp_b.sh" --target gpu-b-h100-vllm -p
python gpu-bridge/client.py monitor --all
```

Agent routing rule: infer required labels from the task, inspect online node ids with `monitor --all`, then submit to a `node_id` containing all required labels. `monitor --all` hides stale nodes by default using a 60s monitor-file heartbeat TTL; use `--include-stale` only for diagnosis. If no online node id matches, ask the user instead of guessing. Non-default daemons only consume tasks explicitly targeted to their `node_id`.

## Patterns

### Single command
```bash
python gpu-bridge/client.py run "nvidia-smi" --target gpu-a-h200-megatron -f
```

### Long training job
```bash
python gpu-bridge/client.py run "bash train.sh" --target gpu-a-h200-megatron -t 86400 -f
```

### Parallel jobs
```bash
python gpu-bridge/client.py run "python exp1.py" --target gpu-a-h200-megatron -p
python gpu-bridge/client.py run "python exp2.py" --target gpu-a-h200-megatron -p
python gpu-bridge/client.py run "python exp3.py" --target gpu-b-h100-vllm -p
python gpu-bridge/client.py wait --all
python gpu-bridge/client.py history -n 3
```

### Check server status before submit
```bash
python gpu-bridge/client.py monitor --all
```

### Investigate failure
```bash
python gpu-bridge/client.py status <task_id>
python gpu-bridge/client.py logs <task_id>
```
