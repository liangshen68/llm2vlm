#!/bin/bash
# Launch LLM2VLM training with automatic multi-GPU support.
#
# Usage:
#   bash run/launch_train.sh                        # auto-detect all GPUs
#   bash run/launch_train.sh 4                      # use 4 GPUs
#   bash run/launch_train.sh 4 --optimal            # 4 GPUs with auto-tuning
#   bash run/launch_train.sh 1 --use_ocr_data       # single GPU, explicit
#   CUDA_VISIBLE_DEVICES=0,1 bash run/launch_train.sh 2  # specific GPUs
#
# For single-GPU without torchrun overhead:
#   python train.py [args]

set -euo pipefail

NUM_GPUS="${1:-}"

if [ -z "$NUM_GPUS" ]; then
    NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
    echo "Auto-detected $NUM_GPUS GPU(s)"
    EXTRA_ARGS=("${@}")
else
    shift
    EXTRA_ARGS=("${@}")
fi

if [ "$NUM_GPUS" -eq 1 ]; then
    echo "Single-GPU mode"
    exec python3 train.py "${EXTRA_ARGS[@]}"
else
    echo "Multi-GPU mode: $NUM_GPUS GPUs via torchrun"
    exec torchrun --nproc_per_node="$NUM_GPUS" train.py "${EXTRA_ARGS[@]}"
fi
