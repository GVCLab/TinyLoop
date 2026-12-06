#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-4}" train_recovery.py "$@"
