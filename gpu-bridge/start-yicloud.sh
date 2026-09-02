#!/usr/bin/env bash
set -Eeuo pipefail

# YiCloud injects these variables for every replica of a distributed Job.
: "${JOB_ID:?YiCloud did not provide JOB_ID}"
: "${NODE_RANK:?YiCloud did not provide NODE_RANK}"
: "${NODE_COUNT:?YiCloud did not provide NODE_COUNT}"
: "${MASTER_ADDR:?YiCloud did not provide MASTER_ADDR}"

if [[ ! "$NODE_RANK" =~ ^[0-9]+$ ]] || [[ ! "$NODE_COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "NODE_RANK and NODE_COUNT must be non-negative integers" >&2
    exit 2
fi
if (( NODE_RANK >= NODE_COUNT )); then
    echo "NODE_RANK must be smaller than NODE_COUNT" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${GPU_BRIDGE_PYTHON:-python3}"
cluster_id="${GPU_BRIDGE_CLUSTER_ID:-$JOB_ID}"
node_id="${GPU_BRIDGE_NODE_ID:-node-$NODE_RANK}"

daemon_args=(
    "$script_dir/daemon.py"
    --cluster-id "$cluster_id"
    --node-id "$node_id"
)

if [[ "$NODE_RANK" == "0" ]]; then
    role="coordinator"
    advertise_address="${GPU_BRIDGE_ADVERTISE_ADDRESS:-$MASTER_ADDR}"
    daemon_args+=(--coordinator)
else
    role="agent"
    advertise_address="${GPU_BRIDGE_ADVERTISE_ADDRESS:-$(hostname -f)}"
fi
daemon_args+=(--advertise-address "$advertise_address")

command=("$python_bin" "${daemon_args[@]}")
if [[ -n "${GPU_BRIDGE_DAEMON_TIMEOUT_SECONDS:-}" ]]; then
    if [[ ! "$GPU_BRIDGE_DAEMON_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
        echo "GPU_BRIDGE_DAEMON_TIMEOUT_SECONDS must be a positive integer" >&2
        exit 2
    fi
    command=(timeout -s TERM "${GPU_BRIDGE_DAEMON_TIMEOUT_SECONDS}s" "${command[@]}")
fi

echo "Starting GPU-Bridge node $node_id as $role in cluster $cluster_id"
exec "${command[@]}"
