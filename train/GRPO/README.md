# GRPO — Reinforcement Fine-Tuning

Continues training the LoRA adapter produced by [SFT](../SFT/README.md) with
**GRPO** (Group Relative Policy Optimization; TRL's `GRPOTrainer`, run through
Unsloth). For each prompt it samples `--num_generations` completions and scores
them with two rule-based rewards: one for the `<think>…</think><answer>…</answer>`
format and one for whether the `<answer>` matches the gold label.

Files:
| File | Role |
| --- | --- |
| `train_grpo.py` | The GRPO trainer (data loading, model load, GRPOConfig, training, saving) |
| `rewards.py` | Reward functions (stdlib only; unit-tested in `tests/test_grpo_reward.py`) |

## Requirements

- A CUDA GPU and the training stack: run from the **repo root** with the package
  installed (`pip install -e ".[train]"`). The script imports `openmedreason`
  and its sibling `rewards.py`.
- The `get_rope_index` patch (see [Stability](#stability)) applies only on
  transformers ≥ 5.3, where `get_rope_index` takes `mm_token_type_ids`. On older
  versions — including the `transformers==4.57.1` pinned by the `train` extra —
  it is skipped (`[startup] transformers < 5.3: … skipping rope patch`) and the
  native method is used.

## Data

GRPO reads **`data/grpo_subset.json`** by default (`--dataset_path`). This file
is **not included, and no script in this repo builds it**; you provide it. In
the paper (Appendix B.2.1, Table 17) the GRPO set had 5,120 examples, all taken
from held-out splits not used for SFT:

| Source | Examples |
| --- | ---: |
| OpenMedReason | 3,000 |
| PMC-VQA | 2,000 |
| SLAKE | 40 |
| VQA-RAD | 40 |
| PathVQA | 40 |
| **Total** | **5,120** |

The file uses the same conversations+image format that
[`train/SFT/build_dataset.py`](../SFT/build_dataset.py) writes: a JSON array
(or JSONL, one record per line, if the file ends in `.jsonl`):

```json
{
  "conversations": [
    {"from": "human", "value": "<image>\nWhich is the most likely diagnosis?\nA. ...\nB. ..."},
    {"from": "gpt",   "value": "<think>...</think>\n<answer>B</answer>"}
  ],
  "image": "data/images/openmed/openmed_train_000001.jpg",
  "id": "openmed::1",
  "source": "openmed"
}
```

`build_dataset.py` can write the OpenMedReason rows in this format, e.g.
`python train/SFT/build_dataset.py --split "train[:3000]" --output data/grpo_openmed.json --images-dir data/images/grpo_openmed`.
Image file names include the split/slice (e.g. `openmed_train_3000_6000_000000.jpg`
for `--split "train[3000:6000]"`), so slices never overwrite each other. Rows
from other sources must be converted to the same format yourself.

How `train_grpo.py` uses each record:

- **Prompt:** one user turn holding the image and
  `openmedreason.dataset.format.build_user_prompt(question)` — the same prompt
  SFT trains on and `evaluation/generate.py` uses: `<image>` markers and Qwen
  vision tokens removed, line breaks kept, then a blank line and
  `First give your reasoning between <think> and </think>, then the final answer (the option letter only, e.g. A, B, C, D) between <answer> and </answer>.`
- **Gold label:** the text inside the first `<answer>…</answer>` of the `gpt`
  turn; if there is none, the text after `</think>`; otherwise the whole `gpt`
  value. It is compared to the model's answer by exact match after
  canonicalization (below), so it should be what the prompt asks for: the option
  letter.
- **Dropped rows:** `source` listed in `--exclude_sources` or containing `test`
  (any case); no `image`, or an image path that does not exist (relative paths
  resolve against the working directory, after `OPENMEDREASON_PATH_REMAPS`
  rewriting); no `human` or `gpt` turn; an empty gold label. Only a single
  `image` path string is read; an `images` list is not supported.
- **Images:** scaled down (never up) so the longest side is at most 384 px
  (`VISION_MAX_SIDE_PX`), then each side is rounded to the nearest multiple of
  `patch_size × merge_size` (28 for Qwen2.5-VL); the image processor's
  `max_pixels` is set to 384². If a prompt (text tokens plus image tokens) would
  exceed `--max_prompt_length − 32`, the 384 px limit is lowered in 28 px steps
  (while it stays ≥ 56 px), and the row is dropped if it still doesn't fit. The
  script prints `[prompt-fit] kept=… dropped=… shrunk=…`.

## Reward

`train_grpo.py` passes two reward functions from `rewards.py` to TRL, which adds
them with equal weight:

| Reward | Signal |
| --- | --- |
| `formatting_reward_func` | **+1.0** for exactly one `<think>…</think>` block, **+1.0** for exactly one `<answer>…</answer>` block; **−2.0** for each of those that is repeated; **−2.0** if both blocks are present but `<answer>` opens before `</think>` (wrong order); **−1.0** per unclosed tag (`<think>` with no `</think>`, `<answer>` with no `</answer>`; usually a truncated generation) |
| `correctness_reward_func` | **+2.0** if the completion has exactly one `<answer>` block and its canonical form equals the gold label's, else **0.0** (no partial credit) |

Canonical form (`answer_canonical`, applied to both sides): if the text contains
`\boxed{…}`, the last boxed payload, otherwise the whole text; either way
lowercased, with whitespace collapsed and trailing periods removed. So `A`, `a`,
`A.`, `\boxed{A}` and `\boxed{A.}` all match gold `A`, but `A. Right-dominant`
does not.
`GRPO_DEBUG_REWARDS=1` prints the gold and model answer keys for the first
completion of each correctness-reward call.

## Hyperparameters

Defaults in `train_grpo.py`, next to the values the paper reports for its GRPO
run (Appendix B.2). Several defaults differ from the paper:

| Flag | Default | Paper |
| --- | --- | --- |
| `--learning_rate` | `5e-6` | `1e-6` |
| `--weight_decay` | `0.1` | `0.1` |
| `--warmup_ratio` | `0.1` | `0.1` |
| `--max_grad_norm` | `0.1` | `0.5` |
| `--batch_size` (per device) | `1` | `1` |
| `--gradient_accumulation_steps` | `1` | `8` |
| `--num_generations` | `4` | `8` |
| `--max_prompt_length` | `1024` | `3072` |
| `--max_completion_length` | `1024` | `2048` |
| `--max_seq_length` | `4096` | `8192` (sequence budget) |
| `--loss_type` | `dr_grpo` | `dr_grpo` |
| `--importance_sampling_level` | `sequence` (GSPO) | `token` (GRPO) |
| `--beta` (KL coefficient) | `0.0` (no KL term, no reference pass) | `0.04` |
| `--epsilon` | `0.2` | `0.2` |
| `--epsilon_high` | unset (equals `--epsilon`) | `0.28` |
| `--max_epochs` / `--max_steps` | `1` / `-1` | not stated |

Fixed in the code (no flag): `adamw_8bit` (β1 0.9, β2 0.99), cosine LR
schedule, bf16, `mask_truncated_completions=False`, `log_completions=True`.
The seed is `--seed` (default 23).

To run with every hyperparameter the paper reports (it trained on 2 H200 GPUs
with `accelerate`):

```bash
accelerate launch --num_processes 2 train/GRPO/train_grpo.py \
    --sft_adapter_path checkpoints/<sft-run>/lora_adapter \
    --dataset_path     data/grpo_subset.json \
    --learning_rate 1e-6 --max_grad_norm 0.5 \
    --gradient_accumulation_steps 8 --num_generations 8 \
    --max_prompt_length 3072 --max_completion_length 2048 --max_seq_length 8192 \
    --importance_sampling_level token --beta 0.04 --epsilon 0.2 --epsilon_high 0.28
```

Notes:

- TRL needs `batch_size × gradient_accumulation_steps × number of GPUs` to be a
  multiple of `--num_generations`. When it isn't, Unsloth prints a notice and
  sets the per-device batch size to `--num_generations`; with the defaults on
  one GPU (1 × 1 × 1 vs 4 generations) training runs with a per-device batch of 4.
- `--max_prompt_length` always sets the prompt-fit budget above. It is also
  passed to `GRPOConfig`, but recent TRL versions no longer have that field;
  unsupported `GRPOConfig` fields are dropped with a printed
  `[grpo-config] ... dropping` message.
- `--enable_thinking` (default on) is passed to the chat template as
  `enable_thinking`. Qwen2.5-VL's chat template ignores it, so it has no effect
  with this model; the prompt above always asks for `<think>` and `<answer>`.
- `--load_in_4bit` loads the model in 4-bit (off by default).

## Stability

`train_grpo.py` includes these workarounds for crashes in long multi-GPU runs:

- **`get_rope_index` patch**: rebuilds `mm_token_type_ids` from `input_ids` so
  TRL's left-padded VLM generation can't desync vision tokens (the `shape
  mismatch [3, N] vs [3, M]` crash). Applied only on transformers ≥ 5.3 (see
  [Requirements](#requirements)).
- **Prompt-fit budget**: images are shrunk so every prompt fits
  `--max_prompt_length`, so prompt truncation never cuts image tokens (the
  other source of rope mismatches).
- **DDP attribute forwarding**: lets Unsloth's `compute_loss` read
  `model.config` through `DistributedDataParallel` under multi-GPU.
- **Forced generation length**: Unsloth resets `max_new_tokens` to 256 when the
  trainer is built; the script sets it back to `--max_completion_length`.
- **TRL-version-tolerant config**: `GRPOConfig` fields the installed TRL doesn't
  accept are dropped with a printed message instead of failing.
- **Compiled-cache cleanup**: on startup (local rank 0 only) the script deletes
  Unsloth's compiled cache, `$UNSLOTH_COMPILE_LOCATION` (default
  `./unsloth_compiled_cache/` in the working directory), so kernels compiled for
  another model or shape are never reused.

## How to run

**1. Export an SFT adapter** (from the [SFT](../SFT/README.md) step):

```bash
python train/SFT/export_sft_checkpoint.py \
    --lightning_ckpt checkpoints/<sft-run>/last.ckpt \
    --output_dir     checkpoints/<sft-run>/lora_adapter
```

**2. Run GRPO** from that adapter (default hyperparameters):

```bash
python train/GRPO/train_grpo.py \
    --sft_adapter_path checkpoints/<sft-run>/lora_adapter \
    --dataset_path     data/grpo_subset.json \
    --output_dir       ./checkpoints/grpo \
    --wandb_project    openmedreason-grpo
```

For multi-GPU, launch with `accelerate launch --num_processes <N> train/GRPO/train_grpo.py ...`
(see the paper-configuration command above).

Logging goes to Weights & Biases only when `--wandb_project` is set
(`--wandb_entity` optional; `--run_name` defaults to `openmedreason-grpo`);
otherwise nothing is reported. GRPO samples `--num_generations` completions per
prompt, so it needs much more memory and time than SFT.

**Outputs** (under `--output_dir`, default `./checkpoints/grpo`):

- `checkpoint-<step>/`: trainer checkpoints every `--save_steps` (default 100);
  `--save_total_limit` caps how many are kept (default: all).
- `grpo_lora/`: the final LoRA adapter and tokenizer. Pass it to
  `evaluation/generate.py --adapter_path` to evaluate (see
  [`evaluation/README.md`](../../evaluation/README.md)).
- `grpo_merged_16bit/`: the merged 16-bit model, only with `--save_merged_16bit`.
