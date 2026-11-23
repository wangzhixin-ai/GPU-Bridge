# GPU-Bridge

通过共享文件系统在远程 GPU 机器上执行命令和脚本的工具。

## 架构说明

本系统由两部分组成：

- **daemon（守护进程）**：运行在目标 GPU 机器上，轮询任务目录并执行任务
- **client（客户端）**：运行在任何能访问共享文件系统的机器上，提交和管理任务

两者通过共享文件系统（`gpu-bridge/tasks/`）中的 JSON 文件进行通信，无需网络连接。

对于由外部平台一次性分配的多机多卡资源，GPU-Bridge 还支持 allocation cluster：一个
Coordinator 负责全局调度，每台机器运行一个 Agent。同一个 cluster 同时只执行一个用户
任务，任务可以申请 allocation 中任意数量的 GPU。

## 快速开始

### 1. 启动守护进程（在目标 GPU 机器上）

```bash
# 默认 4 个并行 worker
python gpu-bridge/daemon.py

# 自定义并行数
python gpu-bridge/daemon.py --max-workers=8

# 多机器场景：给每台 GPU 机器指定唯一 node id
python gpu-bridge/daemon.py --node-id=gpu-a-h200-megatron --max-workers=4
python gpu-bridge/daemon.py --node-id=gpu-b-h100-vllm --max-workers=4

# 空闲时自动运行 GPU 利用率任务，有真实任务时自动停止
python gpu-bridge/daemon.py --node-id=gpu-a-h200-megatron --idle-gpu-burn

# 停止守护进程
python gpu-bridge/daemon.py --stop
python gpu-bridge/daemon.py --node-id=gpu-a-h200-megatron --stop
```

### 2. 提交任务（在客户端）

```bash
# 执行 shell 命令
python gpu-bridge/client.py run "nvidia-smi"

# 执行并实时查看输出
python gpu-bridge/client.py run "python train.py --epochs 10" -f

# 指定工作目录和超时时间（秒）
python gpu-bridge/client.py run "bash train.sh" -w /path/to/project -t 3600

# 指定目标 GPU 机器
python gpu-bridge/client.py run "bash train_a.sh" --target gpu-a-h200-megatron -f
python gpu-bridge/client.py run "bash train_b.sh" --target gpu-b-h100-vllm -f

# 执行 Python 脚本（会将脚本文件复制到远程机器）
python gpu-bridge/client.py run-script my_script.py -f
python gpu-bridge/client.py run-script my_script.py --target gpu-a-h200-megatron -f

# 同步文件到远程机器指定路径
python gpu-bridge/client.py sync local_file.py local_dir/ /target/path
```

## 任务管理

### 查看任务状态

```bash
# 列出所有任务
python gpu-bridge/client.py list

# 按状态过滤（pending / running / done / failed / cancelled）
python gpu-bridge/client.py list -s running

# 查看单个任务详情
python gpu-bridge/client.py status <task_id>
```

### 查看任务输出

```bash
# 查看已完成任务的输出
python gpu-bridge/client.py logs <task_id>

# 实时跟踪输出（类似 tail -f）
python gpu-bridge/client.py logs <task_id> -f
```

即使执行过 `clean` 清理了运行时数据，`logs` 命令仍可读取持久日志。

### 取消任务

```bash
# 发送取消信号
python gpu-bridge/client.py cancel <task_id>

# 取消并等待任务完全终止（推荐）
python gpu-bridge/client.py cancel <task_id> --wait
```

取消流程：先发送 SIGTERM 给进程组，等待 5 秒，若仍未退出则发送 SIGKILL。

### 清理任务数据

```bash
# 清理已完成/失败/取消的任务（仅清理 tasks/ 目录）
python gpu-bridge/client.py clean

# 清理全部任务
python gpu-bridge/client.py clean -a
```

`clean` 只删除 `tasks/` 目录下的运行时数据，`logs/` 目录下的持久日志不受影响。

## 并行执行

守护进程默认支持 4 个任务同时执行。

```bash
# 提交多个任务（不加 -f，使用 -p 标记并行意图）
python gpu-bridge/client.py run "python job1.py" -p
python gpu-bridge/client.py run "python job2.py" -p
python gpu-bridge/client.py run "python job3.py" -p

# 等待全部完成
python gpu-bridge/client.py wait --all

# 也可以等待指定任务
python gpu-bridge/client.py wait <id1> <id2> <id3>
```

## 空闲 GPU 利用率任务

daemon 可选支持 idle workload：当该节点没有 pending/running 任务时自动启动一个利用率进程；一旦有任务提交到该节点，daemon 会先停止 idle workload，再执行真实任务；真实任务全部结束后自动恢复 idle workload。

```bash
# 内置 PyTorch CUDA matmul 循环，使用 daemon 当前 Python 环境
python gpu-bridge/daemon.py --node-id=dmodel --max-workers=4 --idle-gpu-burn

# 或者使用自定义长驻命令
python gpu-bridge/daemon.py --node-id=siirl --idle-command "python3 /path/to/idle_gpu.py"

# 也可以用环境变量配置
GPU_BRIDGE_IDLE_COMMAND="python3 /path/to/idle_gpu.py" python gpu-bridge/daemon.py --node-id=siirl
```

说明：

- `--idle-gpu-burn` 依赖 daemon 所在环境可 `import torch` 且 CUDA 可用。
- idle workload 以独立进程组运行，任务到来时按 SIGTERM -> SIGKILL 停止。
- idle 日志写入 `gpu-bridge/nodes/<node_id>/idle.log`。
- `client.py monitor` 会显示 `Idle workload: running/stopped`，JSON 中对应 `idle_workload_running`。

## 多机多卡资源池（推荐）

假设外部平台分配了 8 台机器、每台 8 张卡。平台应在每台机器上启动一个 daemon，并让
其中一台担任 Coordinator。所有进程必须访问同一个 GPU-Bridge 共享目录。

```bash
# node-0：Coordinator 同时也是本机 Agent
python gpu-bridge/daemon.py \
  --cluster-id=allocation-123 \
  --node-id=node-0 \
  --coordinator \
  --advertise-address=node-0

# node-1 ... node-7：普通 Agent
python gpu-bridge/daemon.py \
  --cluster-id=allocation-123 \
  --node-id=node-1 \
  --advertise-address=node-1
```

daemon 优先使用启动环境中的 `CUDA_VISIBLE_DEVICES` 作为本节点的 GPU 资源池。因此，在
容器或调度系统的 allocation 内启动时，不会使用 allocation 之外的 GPU。也可以显式传入
`--gpu-slots=GPU-xxx,GPU-yyy`。

提交一个 32 卡任务：

```bash
python gpu-bridge/client.py run \
  "python train.py" \
  --cluster allocation-123 \
  --gpus 32 \
  --launcher distributed \
  --timeout 86400 \
  -f
```

同一个 cluster 同时只运行一个任务，其他任务保持 `pending`。任务会紧凑地使用节点，例
如在 8 卡节点上申请 20 卡时，placement 为 `8 + 8 + 4`。

### Launcher 模式

- `distributed`（默认）：每张 GPU 启动一个命令进程，并设置 `MASTER_ADDR`、
  `MASTER_PORT`、`WORLD_SIZE`、`RANK`、`LOCAL_RANK`、`LOCAL_WORLD_SIZE`。适合使用
  `torch.distributed.init_process_group(env://)` 的训练程序。
- `single`：命令只启动一次，申请的 GPU 必须能全部放在同一台机器上。进程通过
  `CUDA_VISIBLE_DEVICES` 看到这些 GPU。
- `per-node`：每个被选中的节点启动一次命令，适合由用户命令继续启动本机 worker 的
  Megatron、DeepSpeed 等启动方式。

查看 cluster 节点和取消任务：

```bash
python gpu-bridge/client.py monitor --cluster allocation-123
python gpu-bridge/client.py list --cluster allocation-123
python gpu-bridge/client.py cancel <task_id> --wait
```

`--advertise-address` 必须是其他训练节点可访问的地址。共享文件系统负责 Bridge 控制消息，
但多节点训练本身仍需要节点间网络可达。

### YiCloud 启动

YiCloud 多机任务会在每个节点执行相同的启动命令，并注入 `JOB_ID`、`NODE_RANK`、
`NODE_COUNT`、`MASTER_ADDR` 和 `PROC_PER_NODE`。仓库提供了启动包装器，任务命令只需：

```bash
bash <GPU-Bridge挂载目录>/gpu-bridge/start-yicloud.sh
```

不需要设置 `GPU_BRIDGE_DIR`，脚本会根据自身位置找到 `daemon.py`。它自动把
`NODE_RANK=0` 配置为 Coordinator，其他节点配置为 Agent；所有节点使用 `JOB_ID` 作为
共同的 cluster id，并使用 `node-<NODE_RANK>` 作为唯一 node id。

可选环境变量：

- `GPU_BRIDGE_DAEMON_TIMEOUT_SECONDS`：为 daemon 设置正整数秒级时限；默认不限制。
- `GPU_BRIDGE_PYTHON`：Python 可执行文件，默认 `python3`。
- `GPU_BRIDGE_CLUSTER_ID`、`GPU_BRIDGE_NODE_ID`、`GPU_BRIDGE_ADVERTISE_ADDRESS`：覆盖自动值。

### 用完后关闭整个集群

Agent 从能访问共享目录的客户端执行下面的命令。`--cluster` 使用提交任务时的集群 ID，仪电默认使用 Job ID。

```bash
python3 gpu-bridge/client.py shutdown --cluster "$CLUSTER_ID" --wait
```

请求一经接收，客户端会拒绝向该集群提交新任务。Coordinator 会继续调度已经排队的任务，等它们和运行中的任务都结束后，各节点清理空闲负载并退出。如果队列中有无法调度的任务，可用 `list --cluster` 查出任务 ID，再用 `cancel` 取消。

省略 `--wait` 时，命令在发出请求后返回。`--wait` 默认最多等 120 秒，可用 `--timeout 秒数` 调整。超时返回非零，关停请求继续有效，重复执行同一命令可继续等待。

如果 agent 本身运行在 Bridge 提交的最后一个任务里，直接执行 `python3 gpu-bridge/client.py shutdown`，然后正常结束任务。命令会从 `GPU_BRIDGE_CLUSTER_ID` 取得自己的集群 ID。带 `--wait` 的命令应在集群外执行。

仪电 Job 以 `start-yicloud.sh` 为前台入口时，每个副本会随 daemon 正常退出，平台随后结束 Job 并回收资源。`--wait` 成功表示所有预期副本都已回报退出清理完成，平台回收进度可在 Job 详情中查看。所有节点需在启动时加载支持 `shutdown` 的 daemon。

## 指定机器执行（兼容模式）

如果任务只需要在一台指定机器上执行，也可以继续使用原来的静态路由模式。应给每台机器指定唯一 `node_id`，提交任务时用 `--target` 指定目标机器。

推荐命名格式：`<machine>-<device>-<runtime>`，例如 `gpu-a-h200-megatron`、`gpu-b-h100-vllm`。需要多个 label 时继续追加即可，例如 `gpu-a-h200-megatron-torch24`。

```bash
# 在机器 A 上：H200 + megatron 镜像/环境
python gpu-bridge/daemon.py --node-id=gpu-a-h200-megatron --max-workers=4

# 在机器 B 上：H100 + vllm 镜像/环境
python gpu-bridge/daemon.py --node-id=gpu-b-h100-vllm --max-workers=4

# 在客户端提交到指定机器
python gpu-bridge/client.py run "bash exp_a.sh" --target gpu-a-h200-megatron -p
python gpu-bridge/client.py run "bash exp_b.sh" --target gpu-b-h100-vllm -p

# 也可以用环境变量设置默认目标
GPU_BRIDGE_TARGET_NODE=gpu-a-h200-megatron python gpu-bridge/client.py run "nvidia-smi" -f
```

daemon 的消费规则：

- `--node-id=gpu-a-h200-megatron` 只消费 `target_node == "gpu-a-h200-megatron"` 的任务。
- 未指定 `--node-id` 的默认 daemon 使用 `node_id=default`，会兼容消费没有 `target_node` 的旧任务。
- 非 default daemon 默认不会消费未指定目标的任务；如确实需要，可加 `--accept-untargeted`。

查看指定目标的任务：

```bash
python gpu-bridge/client.py list --target gpu-a-h200-megatron
python gpu-bridge/client.py history --target gpu-b-h100-vllm
```

## 机器监控

守护进程每 5 秒采集一次机器状态（GPU、CPU、内存），单机兼容模式可读取 `monitor.json`；多机器模式写入 `nodes/<node_id>/monitor.json`。`monitor --all` 默认只显示 60 秒内更新过的在线节点，机器异常关机后会自动从默认列表里消失。

```bash
# 查看当前状态
python gpu-bridge/client.py monitor

# 查看指定机器或全部在线机器（默认只显示 monitor 文件 60 秒内有 heartbeat 的节点）
python gpu-bridge/client.py monitor --node gpu-a-h200-megatron
python gpu-bridge/client.py monitor --all

# 排查异常关机/离线节点时，显示过期 monitor
python gpu-bridge/client.py monitor --all --include-stale

# 持续刷新（每 5 秒）
python gpu-bridge/client.py monitor -f

# 输出原始 JSON（方便程序解析）
python gpu-bridge/client.py monitor --json
```

输出示例：
```
=== GPU Status ===

  GPU 0: NVIDIA H200  Mem: 9395/143771 MB  Util: 85%  Temp: 75C
  GPU 1: NVIDIA H200  Mem: 9394/143771 MB  Util: 95%  Temp: 69C
  ...

  Load: 9.6 12.6 13.5
  Memory: 88174 / 1031694 MB

  Running tasks: 20260401_034156_8ja5qr
  Idle workload: stopped
```

## 历史记录

所有执行完的任务（包括成功、失败、取消的）都会保存在 `logs/` 中，不受 `clean` 影响。兼容模式写入 `logs/history.jsonl`，allocation cluster 按任务写入 `logs/history/<task_id>.json`；`client.py history` 会合并显示两者。

```bash
# 查看全部历史
python gpu-bridge/client.py history

# 最近 10 条
python gpu-bridge/client.py history -n 10

# 按状态过滤
python gpu-bridge/client.py history -s failed

# JSON 格式输出
python gpu-bridge/client.py history --json
```

## 目录结构

```
gpu-bridge/
├── daemon.py          # 守护进程（运行在目标 GPU 机器上）
├── client.py          # 客户端 CLI（运行在任意能访问共享文件系统的机器上）
├── tasks/             # 运行时工作区（clean 可删除）
│   └── <task_id>/
│       ├── meta.json      # 任务元信息（状态、命令等）
│       ├── result.json    # 执行结果（退出码、完成时间）
│       └── output.log     # 合并的标准输出+标准错误
├── logs/              # 持久日志（clean 不删除）
│   ├── history.jsonl      # 所有任务的执行记录
│   ├── history/<task_id>.json # allocation cluster 历史记录
│   └── <task_id>/
│       ├── output.log     # 兼容模式输出日志副本
│       └── nodes/<node_id>/<rank>.log # cluster 分节点/rank 日志
├── nodes/             # 多机器 daemon 运行时状态
│   └── <node_id>/
│       ├── monitor.json   # 该机器状态快照
│       └── daemon.pid     # 该机器守护进程 PID
├── monitor.json       # 旧版/兼容机器状态快照
├── daemon.pid         # 旧版/兼容守护进程 PID 文件
└── clusters/          # allocation cluster 控制状态
    └── <cluster_id>/
        ├── active.json
        ├── assignments/<node_id>/
        ├── results/<task_id>/<attempt_id>/
        └── nodes/<node_id>/monitor.json
```

## 任务状态流转

```
pending → running → done      （正常完成，exit_code=0）
pending → running → failed    （执行失败，exit_code≠0）
pending → running → cancelled （用户取消，exit_code=-15）
```

allocation cluster 在 `pending` 和 `running` 之间还会短暂进入 `preparing` 状态。

## 注意事项

- 任务 ID 格式为 `YYYYMMDD_HHMMSS_xxxxxx`，基于提交时间自动生成
- 默认超时 300 秒（5 分钟），可通过 `-t` 参数调整
- `run-script` 会将脚本文件复制到任务目录，目标机器上不需要预先存在该文件
- `sync` 用于将本地文件/目录同步到目标机器上的指定路径
- 守护进程通过 SIGTERM/SIGINT 信号优雅退出，会自动清理所有活跃进程
