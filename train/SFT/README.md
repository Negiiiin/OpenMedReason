# SFT — Supervised Fine-Tuning

LoRA fine-tuning of **Qwen2.5-VL-7B-Instruct** (Unsloth `FastVisionModel`,
PyTorch Lightning) on the OpenMedReason reasoning traces
([`neginb/OpenMedReason`](https://huggingface.co/datasets/neginb/OpenMedReason),
train split). The model learns to produce a `<think>…</think>` reasoning trace
followed by `<answer>X</answer>` (exact format below).

Files:
| File | Role |
| --- | --- |
| `build_dataset.py` | Download `neginb/OpenMedReason` → `data/dataset.json` + JPEG images |
| `jsonio.py` | Streaming JSON helpers used by `build_dataset.py` |
| `train.py` | The trainer (LoRA config, optimizer, checkpointing) |
| `sh_train.sh` | Launch wrapper (`torchrun`; SLURM-aware) with the training configuration |
| `export_sft_checkpoint.py` | Lightning `.ckpt` → HF LoRA adapter (input to GRPO) |

> Run every command from the **repo root** so relative paths (`data/`,
> `checkpoints/`) resolve consistently. `build_dataset.py` only needs the base
> install (`pip install -e .`); `train.py` and `export_sft_checkpoint.py` need
> the GPU stack (`pip install torch`, then `pip install -e ".[train]"`).
> Training needs CUDA GPUs; `sh_train.sh` is set up for one node with 2 GPUs
> (the paper's SFT run used 2× H200).
> Set `HF_TOKEN` if your Hugging Face access needs it (`build_dataset.py` passes
> it to `load_dataset`; it is not saved to disk). Training always logs to Weights & Biases: set
> `WANDB_API_KEY` (and optionally `WANDB_ENTITY`), or `WANDB_MODE=offline`.

## 1. Build the dataset

Downloads the train split, saves each image as a JPEG, and writes
**`data/dataset.json`** — the file training reads. Output is written to a
temporary file and then moved into place, so an interrupted run never leaves a
partial `dataset.json`; images that already exist on disk are not re-saved.

```bash
python train/SFT/build_dataset.py
# → data/dataset.json + data/images/openmed/
```

Options: `--repo-id` (default `neginb/OpenMedReason`, or a local snapshot
directory), `--split` (`train`; slice syntax such as `train[:300]` works),
`--output` (`data/dataset.json`), `--images-dir` (`data/images/openmed`),
`--cache-dir` (default: the `datasets` library default, which honours
`$HF_DATASETS_CACHE` / `$HF_HOME`), `--input` (an
existing materialized JSON/JSONL whose records are copied in front of the
OpenMedReason rows), `--force` (allow `--output` to equal `--input`).

Each record (a JSON array of these):

```json
{
  "conversations": [
    {"from": "human", "value": "<image>\n<question stem>\n\nA. ...\nB. ...\nC. ...\nD. ..."},
    {"from": "gpt",   "value": "<think>\n<reasoning>\n</think>\n<answer>X</answer>"}
  ],
  "image": "data/images/openmed/openmed_train_000000.jpg",
  "id": "openmed::0",
  "source": "openmed"
}
```

The `gpt` value is the dataset's `reasoning` field verbatim. With the default
`--images-dir`, image paths are relative to the directory `build_dataset.py` was
run from. Image files are named `openmed_<split>_<index>.jpg`, where `<split>`
is `--split` with non-alphanumerics replaced by `_` (e.g. `train`,
`train_1000_2000`) and `<index>` is the row's position within `--split` (`id` is
`openmed::<index>`); an image file that already exists is reused, not
rewritten. The 7 train rows without an embedded image (indices 20393, 61254,
102622, 118016, 128473, 129663, 144040) are written with `"image": ""` and
dropped at load time.

### What training sees

When loading, `openmedreason.dataset.load_vision_dataset`:

- keeps only records whose `source` is in the `SFT_INCLUDE_SOURCES` allowlist in
  [`openmedreason/dataset/load.py`](../../openmedreason/dataset/load.py)
  (default `{"openmed"}`; applied to the training file only, not to the
  validation file);
- drops records whose image path is empty or does not exist (train and
  validation). `OPENMEDREASON_PATH_REMAPS="old_prefix=new_prefix,..."` rewrites
  image-path prefixes at load time.

Each record is then turned into a chat by
[`format_as_conversation`](../../openmedreason/dataset/format.py):

- **User turn:** the image(s), then `build_user_prompt(question)`: the question
  with vision placeholders such as `<image>` removed (line breaks kept),
  followed by a blank line and the answer-format instruction
  `ANSWER_FORMAT_INSTRUCTION` (*"First give your reasoning between `<think>` and
  `</think>`, then the final answer (the option letter only, e.g. A, B, C, D)
  between `<answer>` and `</answer>`."*). GRPO and evaluation use the same
  prompt. No system prompt is added.
- **Assistant turn (the training target):** the `<think>` and `<answer>` blocks
  are split out of the `gpt` value and recombined as

  ```text
  <think>
  {reasoning}
  </think>
  <answer>{X}</answer>
  ```

  where `{X}` is the option letter — the format the GRPO reward and the
  evaluation scripts parse. With `--enable_reasoning False` the target is just
  `<answer>{X}</answer>`.

Loss is computed on the assistant turn only (Unsloth
`UnslothVisionDataCollator` with `train_on_responses_only=True`).

## 2. Run SFT

`sh_train.sh` launches `train.py` with the training configuration and reads
its paths from the environment (defaults shown):

```bash
DATASET_PATH=data/dataset.json \
BASE_CHECKPOINT_DIR=./checkpoints \
MODEL_NAME=unsloth/Qwen2.5-VL-7B-Instruct \
VENV_PATH=/path/to/venv \
bash train/SFT/sh_train.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATASET_PATH` | `data/dataset.json` | Training file (`.json` array or `.jsonl`) |
| `VAL_DATASET_PATH` | *(unset)* | Optional validation file (same format) |
| `BASE_CHECKPOINT_DIR` | `./checkpoints` | Parent directory for run directories |
| `MODEL_NAME` | `unsloth/Qwen2.5-VL-7B-Instruct` | Base model |
| `VENV_PATH` | *(unset)* | If set, `$VENV_PATH/bin/activate` is sourced |
| `REPO_ROOT` | two levels above the script | Directory the script `cd`s into |
| `BASE_WANDB_PROJECT` | `openmedreason` | W&B project |
| `EXPERIMENT_NAME` | `sft` | Middle part of the run name |
| `WANDB_ENTITY` | *(unset)* | W&B entity |
| `RESUME_FROM` | *(unset)* | Run directory to resume (see below) |
| `LAUNCHER` | `torchrun …` (see below) | Override the launch command |
| `MASTER_ADDR` / `MASTER_PORT` | `127.0.0.1` (single node) / `29500` | Rendezvous address |

The run name is `${BASE_WANDB_PROJECT}-${EXPERIMENT_NAME}-<YYYYmmdd-HHMMSS>`,
and checkpoints go to `$BASE_CHECKPOINT_DIR/<run-name>/`.

**Configuration.** `sh_train.sh` passes explicit values that differ from
`train.py`'s own defaults; edit `TRAIN_ARGS` in the script to change them.

| Argument | `sh_train.sh` | `train.py` default |
| --- | --- | --- |
| `--max_seq_length` | 8192 | 4096 |
| `--lora_r` / `--lora_alpha` | 128 / 256 | 16 / 16 |
| `--lora_dropout`, `--use_rslora` | 0, False | 0.0, False |
| `--finetune_vision_layers` | False | True |
| `--finetune_language_layers` / `_attention_modules` / `_mlp_modules` | True | True |
| `--learning_rate` | 1e-4 | 2e-4 |
| `--weight_decay` | 0.01 | 0.01 |
| `--warmup_ratio` | 0.05 | 0.1 |
| `--max_epochs` | 3 | 1 |
| `--batch_size` (per GPU) | 16 | 2 |
| `--gradient_accumulation_steps` | 2 | 1 |
| `--devices` (GPUs per node) / `--strategy` | 2 / `ddp` | 1 / `auto` |
| `--save_top_k` / `--save_every_n_steps` | 8 / 200 | 1 / 500 |
| `--seed`, `--gradient_clip_val`, `--num_workers` | 23, 1.0, 4 | 23, 1.0, 4 |
| `--enable_reasoning`, `--use_gradient_checkpointing` | True, `unsloth` | True, `unsloth` |

Not set by `sh_train.sh` (so `train.py` defaults apply): `--finetune_projector
True`, `--finetune_embeddings False`, `--vision_learning_rate` unset (one
learning rate for all trainable parameters).

The model is loaded in bf16 (no 4-bit) and trained with `bf16-mixed`
precision and AdamW. The learning rate warms up linearly over the first
`warmup_ratio` of optimizer steps, then follows a cosine decay to 0.1× the peak
learning rate. Global batch = `batch_size × gradient_accumulation_steps × GPUs`
= 16 × 2 × 2 = 64, i.e. ≈2.35k optimizer steps per epoch on the 150,239 usable
train rows, ≈7.0k steps over 3 epochs. If `--batch_size 16` runs out of memory,
use `--batch_size 2 --gradient_accumulation_steps 16` (same global batch).

**Launching.**

- **Single node (local or inside a SLURM allocation):** `bash
  train/SFT/sh_train.sh` runs `torchrun --standalone --nproc_per_node=2`. The
  GPU count is `NPROC_PER_NODE=2` in the script.
- **Multi-node:** inside a SLURM allocation that spans more than one node
  (`SLURM_NNODES > 1`, one task per node), the same command launches
  `srun --overlap torchrun --nnodes=$SLURM_NNODES …` with a c10d rendezvous on
  the first node.
- **`sbatch`:** from the repo root, `mkdir -p logs && sbatch
  train/SFT/sh_train.sh`. The `#SBATCH` header holds the resource request (2
  GPUs, 4 CPUs, 200 GB, 100 h; logs to `logs/` relative to the submission
  directory, which SLURM does not create). Because `sbatch` runs a spooled copy
  of the script, it locates `train/SFT/` from `$SLURM_SUBMIT_DIR` (or
  `$REPO_ROOT` if set).
- **Resume:** `RESUME_FROM=./checkpoints/<run-dir> bash train/SFT/sh_train.sh`
  reuses that directory and its name as the run name, and passes
  `<run-dir>/last.ckpt` as `--previous_checkpoint` (the script exits if it does
  not exist).

Or call the trainer directly (note: this uses `train.py`'s defaults from the
table above, not the `sh_train.sh` configuration):

```bash
python train/SFT/train.py \
    --dataset_path data/dataset.json \
    --model_name unsloth/Qwen2.5-VL-7B-Instruct \
    --checkpoint_dir ./checkpoints/my-run --run_name my-run
```

**Checkpointing.** Every `--save_every_n_steps` optimizer steps (once per epoch
with `--save_every_n_steps 0`), Lightning's
`ModelCheckpoint` keeps the best `--save_top_k` checkpoints plus `last.ckpt`
in `--checkpoint_dir`. "Best" is the lowest `val_loss` when a validation file is
given (validation runs once per epoch), otherwise the lowest `train_loss`,
which at save time is the loss of the most recent training batch (averaged
across GPUs). Files are named `<run-name>-epoch=EE-step=SSSS.ckpt`. Each
`.ckpt` holds the full model state
(frozen base weights + LoRA) and the optimizer state.

## 3. Export for GRPO

Extract the LoRA adapter from a Lightning checkpoint into HF format so GRPO can
start from it:

```bash
python train/SFT/export_sft_checkpoint.py \
    --lightning_ckpt checkpoints/<run>/last.ckpt \
    --output_dir     checkpoints/<run>/lora_adapter \
    --model_name     unsloth/Qwen2.5-VL-7B-Instruct
```

The script loads the base model, re-creates the LoRA adapter, loads the
checkpoint's weights into it, and saves the adapter and tokenizer with
`save_pretrained` to `--output_dir`. Feed that directory to GRPO as
`--sft_adapter_path` (see [`../GRPO/README.md`](../GRPO/README.md)).

> The LoRA config must match training. The export defaults are the
> `sh_train.sh` configuration: `--lora_r 128 --lora_alpha 256 --lora_dropout 0
> --use_rslora False --finetune_vision_layers False --finetune_language_layers
> True --finetune_attention_modules True --finetune_mlp_modules True
> --finetune_embeddings False`; pass the values you trained with otherwise. A
> wrong rank fails with a shape mismatch, and the script warns about LoRA keys
> missing from the checkpoint and about adapter keys it could not load; a wrong
> alpha cannot be detected and is written into the adapter config. Other
> option: `--max_seq_length` (default 4096).
