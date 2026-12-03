#!/bin/bash
# Qwen2.5-VL SFT — uses train.py + FastVisionModel (Unsloth).
# Run from the repo root: bash train/SFT/sh_train.sh (locally or inside a SLURM
# allocation), or submit from the repo root with sbatch train/SFT/sh_train.sh
# (run `mkdir -p logs` first). The #SBATCH lines below are the sbatch request.
#SBATCH --job-name=train_2.5_7B
#SBATCH --time=100:00:00
#SBATCH --gres=gpu:2
# One task per node: each runs torchrun, which spawns --nproc_per_node workers.
#SBATCH --ntasks-per-node=1
# 4 CPUs are shared by the 2 torchrun ranks and their num_workers=4 dataloader
# workers each (8 workers); PIL decode is CPU-heavy, so raise this if data
# loading is the bottleneck.
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
# Log paths are relative to the directory sbatch is run from. SLURM does not
# create logs/ — run `mkdir -p logs` there before submitting.
#SBATCH --output=logs/train_qwen2.5_7B_vl_%j_%x.out
#SBATCH --error=logs/train_qwen2.5_7B_vl_%j_%x.err


# ===================================================================================================
# Environment Setup
# ===================================================================================================


# ---------------------------------------------------------------------------
# EDIT THESE for your machine (or export them before calling this script):
#   REPO_ROOT  — repo checkout location
#   VENV_PATH  — Python environment to activate
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# sbatch runs a spooled copy of this script, so locate train/SFT/ from the
# submit directory (the repo root) instead.
if [ ! -f "$SCRIPT_DIR/train.py" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    SCRIPT_DIR="${REPO_ROOT:-$SLURM_SUBMIT_DIR}/train/SFT"
fi
# REPO_ROOT defaults to two levels up from this script (train/SFT/); the script
# cd's there so relative paths (data/, checkpoints/) resolve at the repo root.
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
cd "$REPO_ROOT" || exit 1

VENV_PATH="${VENV_PATH:-}"
if [ -n "$VENV_PATH" ]; then
    source "$VENV_PATH/bin/activate"
fi

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

unset SLURM_TRES_PER_TASK

# Must match GPUs requested per node in #SBATCH --gres (here: 2 GPUs per node).
NPROC_PER_NODE=2

# SLURM_NNODES is set inside the job; default to 1 for local runs.
NUM_NODES="${SLURM_NNODES:-1}"

if [ -n "${SLURM_JOB_ID:-}" ] && [ "${NUM_NODES}" -gt 1 ]; then
    export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)}"
    export MASTER_PORT="${MASTER_PORT:-29500}"
    # --overlap allows launching this step from inside an interactive srun/salloc shell.
    LAUNCHER="${LAUNCHER:-srun --overlap torchrun --nnodes=${NUM_NODES} --nproc_per_node=${NPROC_PER_NODE} --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} --rdzv_id=${SLURM_JOB_ID}}"
else
    # Single-node: force loopback for the rendezvous so ranks don't resolve the
    # box's public FQDN, which may not be routable from the host itself and can
    # cause rank-1 to hang on c10d::TCPStore connect before NCCL init completes.
    export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
    export MASTER_PORT="${MASTER_PORT:-29500}"
    LAUNCHER="${LAUNCHER:-torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}}"
fi

# ===================================================================================================
# --- Configuration ---
# ===================================================================================================

# W&B
BASE_WANDB_PROJECT="${BASE_WANDB_PROJECT:-openmedreason}"
# RUN_NAME below is "${BASE_WANDB_PROJECT}-${EXPERIMENT_NAME}-<timestamp>".
EXPERIMENT_NAME="${EXPERIMENT_NAME:-sft}"
WANDB_ENTITY="${WANDB_ENTITY:-}"

# Directories — override via environment (see EDIT THESE block above).
BASE_CHECKPOINT_DIR="${BASE_CHECKPOINT_DIR:-./checkpoints}"
DATASET_PATH="${DATASET_PATH:-data/dataset.json}"
# Optional validation split — set (export VAL_DATASET_PATH=...) to enable val_loss-monitored checkpointing.
VAL_DATASET_PATH="${VAL_DATASET_PATH:-}"

# Model — Qwen2.5-VL-7B-Instruct (the paper's backbone). Override with export MODEL_NAME=...
# Examples: unsloth/Qwen2.5-VL-7B-Instruct, Qwen/Qwen2.5-VL-7B-Instruct, unsloth/Qwen2.5-VL-3B-Instruct
MODEL_NAME="${MODEL_NAME:-unsloth/Qwen2.5-VL-7B-Instruct}"

# Launcher: export LAUNCHER=... to override; otherwise chosen above from the SLURM node count.

# ===================================================================================================
# --- Build run name & checkpoint dir ---
# ===================================================================================================
# To resume an existing run, set RESUME_FROM before calling this script:
#   RESUME_FROM=./checkpoints/<run-dir> bash train/SFT/sh_train.sh ...
# The script will reuse that dir's name as RUN_NAME and pass last.ckpt automatically.
CKPT_ARG=()
if [ -n "${RESUME_FROM:-}" ]; then
    CHECKPOINT_DIR="${RESUME_FROM}"
    RUN_NAME="$(basename "$CHECKPOINT_DIR")"
    LATEST_CKPT="${CHECKPOINT_DIR}/last.ckpt"
    if [ ! -e "$LATEST_CKPT" ]; then
        echo "ERROR: RESUME_FROM set but last.ckpt not found at $LATEST_CKPT" >&2
        exit 1
    fi
    echo "   ✓ Resuming from $LATEST_CKPT"
    CKPT_ARG=(--previous_checkpoint "$LATEST_CKPT")
else
    TIMESTAMP=$(date +%Y%m%d-%H%M%S)
    RUN_NAME="${BASE_WANDB_PROJECT}-${EXPERIMENT_NAME}-${TIMESTAMP}"
    CHECKPOINT_DIR="${BASE_CHECKPOINT_DIR}/${RUN_NAME}"
    mkdir -p "$CHECKPOINT_DIR"
fi

WANDB_ARGS=(--wandb_project "$BASE_WANDB_PROJECT" --run_name "$RUN_NAME")
if [ -n "$WANDB_ENTITY" ]; then
    WANDB_ARGS+=(--wandb_entity "$WANDB_ENTITY")
fi

# Only pass --val_dataset_path when it is actually set; otherwise train.py
# defaults to no-validation and monitors train_loss for checkpointing.
VAL_ARGS=()
if [ -n "$VAL_DATASET_PATH" ]; then
    VAL_ARGS+=(--val_dataset_path "$VAL_DATASET_PATH")
fi

# ===================================================================================================
# --- Training Arguments ---
# ===================================================================================================
TRAIN_ARGS=(
    # ---- Dataset & model ----
    --dataset_path       "$DATASET_PATH"
    --model_name         "$MODEL_NAME"
    --max_seq_length     8192
    # The dataset stores <think>…</think>\n<answer>X</answer> inline in the gpt
    # turn. format_as_conversation splits it, so with enable_reasoning=True the
    # assistant turn becomes "<think>\n…\n</think>\n\nX" (X = the text inside
    # <answer>…</answer>; the <answer> tags are not part of the target) and
    # train_on_responses_only=True keeps loss on both the CoT and the answer.
    # Flip to False to train on the bare answer X only.
    --enable_reasoning   True

    # ---- LoRA ----
    # r=128/α=256 (α=2r): high-capacity adapter.
    # Drop to r=64/α=128 or r=32/α=64 if you see overfitting at eval.
    --lora_r                    128
    --lora_alpha                256
    --lora_dropout              0
    --use_rslora                False
    --finetune_vision_layers    False
    --finetune_language_layers  True
    --finetune_attention_modules True
    --finetune_mlp_modules      True
    --use_gradient_checkpointing unsloth

    # ---- Optimiser ----
    # vision_learning_rate intentionally omitted: vision tower is frozen
    # (finetune_vision_layers=False), so there are no vision params to scale.
    # Leaving it unset makes configure_optimizers use a single param group.
    --learning_rate      1e-4
    --weight_decay       0.01
    --warmup_ratio       0.05

    # ---- Training loop ----
    --seed                        23
    # 3 epochs over the HF train split (150,246 rows; the 7 rows without an
    # image are dropped at load) ≈ 2.35k optimizer steps/epoch ≈ 7.0k total at
    # global batch 64.
    --max_epochs                  3
    # Qwen2.5-VL-7B + seq 8192 + vision tokens is tight on 80GB H100.
    # bs=16 maximises throughput but WILL OOM on most configurations;
    # if you hit CUDA OOM during the first few steps, fall back to
    # --batch_size 2 --gradient_accumulation_steps 16 (same global batch).
    --batch_size                  16
    # Global batch = per_device_batch * grad_accum * world_size
    #              = 16 * 2 * 2 GPUs = 64
    --gradient_accumulation_steps 2
    --gradient_clip_val           1.0
    --num_workers                 4

    # ---- Distributed ----
    --devices    "${NPROC_PER_NODE}"
    --num_nodes  "${NUM_NODES}"
    --strategy   ddp    # deepspeed

    # ---- Logging ----
    --log_every_n_steps    1

    # ---- Checkpointing ----
    --checkpoint_dir    "$CHECKPOINT_DIR"
    --save_top_k        8
    --save_every_n_steps 200
)

# ===================================================================================================
# --- Launch ---
# ===================================================================================================
set -x
stdbuf -oL -eL ${LAUNCHER:-python} "$SCRIPT_DIR/train.py" \
    "${WANDB_ARGS[@]}"  \
    "${TRAIN_ARGS[@]}"  \
    "${VAL_ARGS[@]}"    \
    "${CKPT_ARG[@]}"
set +x
