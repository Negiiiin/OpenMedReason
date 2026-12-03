<h1 align="center"><b>OpenMedReason</b></h1>

<h3 align="center">Scientific Reasoning Supervision for Medical Vision–Language Models</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2606.12169"><img src="https://img.shields.io/badge/arXiv-2606.12169-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://neurips.cc/"><img src="https://img.shields.io/badge/NeurIPS-2026-6A5AE0?style=for-the-badge" alt="NeurIPS 2026"></a>
  <a href="https://negiiiin.github.io/openmedreason-page/"><img src="https://img.shields.io/badge/Project-Page-0A7EA4?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/neginb/OpenMedReason"><img src="https://img.shields.io/badge/Dataset-OpenMedReason-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Dataset"></a>
</p>

<p align="center">
  <img src="assets/pipeline.jpg" alt="OpenMedReason curation pipeline" width="860">
</p>

**OpenMedReason** is an open medical multimodal reasoning dataset. Each example pairs a
biomedical figure from open-access literature with an exam-style multiple-choice question
and a reasoning trace grounded in the source article, moving from *visual evidence →
medical knowledge → clinical reasoning → answer*. The held-out **OpenMedReason-Bench**
(test split) adds a per-example rubric that scores *how* a model reasons along three
axes: **P**erception, medical **K**nowledge and **R**ationale (PKR).

This repository has the code to:

- **load and prepare** the dataset ([`openmedreason/`](openmedreason), [`train/SFT/build_dataset.py`](train/SFT/build_dataset.py));
- **fine-tune** Qwen2.5-VL-7B-Instruct with LoRA: **SFT** on the reasoning traces, then
  **GRPO** with a verifiable answer reward ([`train/`](train));
- **evaluate** on OpenMedReason-Bench with final-answer accuracy and PKR rubric scoring
  ([`evaluation/`](evaluation)).

Every training target and model output has the form `<think>…</think>` followed by
`<answer>X</answer>`, where `X` is the option letter.

## Data

The dataset is on the Hugging Face Hub at
[`neginb/OpenMedReason`](https://huggingface.co/datasets/neginb/OpenMedReason) (CC BY 4.0).

| Split | Rows | Contents |
| --- | ---: | --- |
| `train` | 150,246 | image, question, reasoning trace, answer |
| `test` (OpenMedReason-Bench) | 1,150 | the same fields plus the PKR rubric |

| Column | Description |
| --- | --- |
| `image` | The biomedical figure (decoded to a `PIL.Image`). 7 train rows and 2 test rows have no image. |
| `question` | The question stem followed by the options, one per line (`A. …`, `B. …`, …). |
| `reasoning` | The reference reasoning. On train it is `<think>…</think>\n<answer>X</answer>`; on test it is plain text without tags. |
| `answer` | The correct option letter. |
| `perception`, `knowledge`, `rationale` | Test only (empty lists on train). The rubric units for each axis: `unit_id`, `topic`, `claim`, `presence_question`, `correctness_question`, `source_quote`, `importance`. |

### Download

Loading through `datasets` downloads and caches the files automatically:

```bash
pip install "datasets>=4.0" pillow     # or: pip install -e .  (see Install)
```

```python
from datasets import load_dataset

ds = load_dataset("neginb/OpenMedReason")      # DatasetDict with "train" and "test"
test = load_dataset("neginb/OpenMedReason", split="test")
```

To keep a local copy of the raw parquet files (~7.5 GB), download them with
`huggingface_hub`:

```bash
hf download neginb/OpenMedReason --repo-type dataset --local-dir data/OpenMedReason
```

```python
ds = load_dataset("data/OpenMedReason")        # the local copy loads the same way
```

`datasets>=4.0` is required, because older versions cannot read the dataset's `List` features.

### Use

```python
ex = ds["train"][0]
ex["image"]          # PIL.Image
ex["question"]       # "…stem…\n\nA. …\nB. …"
ex["reasoning"]      # "<think>…</think>\n<answer>B</answer>"
ex["answer"]         # "B"

bench = ds["test"][0]
for unit in bench["perception"]:
    print(unit["claim"], "|", unit["presence_question"])
```

The prompt used for SFT, GRPO and evaluation is available as a helper (`pip install -e .`):

```python
from openmedreason import build_user_prompt

prompt = build_user_prompt(ex["question"])
# question + "First give your reasoning between <think> and </think>, then the final
#             answer (the option letter only, e.g. A, B, C, D) between <answer> and </answer>."
```

For training, [`train/SFT/build_dataset.py`](train/SFT/build_dataset.py) writes the
train split to `data/dataset.json` in a chat (conversations) format and saves the images
as JPEGs under `data/images/openmed/`:

```bash
python train/SFT/build_dataset.py                               # full train split
python train/SFT/build_dataset.py --split "train[:300]" \
    --output data/dataset_small.json                            # quick slice
python train/SFT/build_dataset.py --repo-id data/OpenMedReason   # from a local copy
```

## Install

Requires Python ≥ 3.11. Run every command from the repo root.

```bash
git clone https://github.com/Negiiiin/OpenMedReason.git && cd OpenMedReason

pip install -e .                                  # data loading / building, answer scoring (CPU)
pip install torch && pip install -e ".[train]"    # SFT, GRPO, generation (CUDA GPU)
pip install -e ".[eval]"                          # PKR judge SDKs (OpenAI / Anthropic)
pip install -e ".[dev]"                           # tests and linters
```

`flash-attn` (in `[train]`) builds against the installed torch, so install torch first.
Set `HF_TOKEN` if your Hugging Face access needs it. SFT always logs to Weights & Biases:
set `WANDB_API_KEY` (and optionally `WANDB_ENTITY`), or `WANDB_MODE=offline`.

## Train

Full guides: [train/SFT/README.md](train/SFT/README.md) ·
[train/GRPO/README.md](train/GRPO/README.md).

```bash
# 1. SFT: build the dataset, then fine-tune (2 GPUs, see sh_train.sh)
python train/SFT/build_dataset.py
DATASET_PATH=data/dataset.json bash train/SFT/sh_train.sh

# 2. Export the SFT checkpoint to a LoRA adapter (input to GRPO and evaluation)
python train/SFT/export_sft_checkpoint.py \
    --lightning_ckpt checkpoints/<run>/last.ckpt \
    --output_dir     checkpoints/<run>/lora_adapter

# 3. GRPO from that adapter, on a GRPO subset you provide (see the GRPO guide)
python train/GRPO/train_grpo.py \
    --sft_adapter_path checkpoints/<run>/lora_adapter \
    --dataset_path     data/grpo_subset.json
```

SFT trains on the sources listed in the `SFT_INCLUDE_SOURCES` allowlist in
[`openmedreason/dataset/load.py`](openmedreason/dataset/load.py) (default `{"openmed"}`).
If a dataset's image paths were written on another machine, set
`OPENMEDREASON_PATH_REMAPS="/old/prefix/=/new/prefix/"`.

## Evaluate

Full guide: [evaluation/README.md](evaluation/README.md). Run generation once on the GPU,
then score the same `predictions.jsonl` both ways.

```bash
# 1. Run the model on the OpenMedReason-Bench test split (omit --adapter_path for the base model)
python evaluation/generate.py \
    --adapter_path checkpoints/<run>/lora_adapter \
    --output evaluation/predictions.jsonl

# 2a. Final-answer accuracy (no API)
python evaluation/eval_answer.py --predictions evaluation/predictions.jsonl

# 2b. PKR rubric scoring (LLM judge; needs an API key)
export OPENAI_API_KEY=...         # or ANTHROPIC_API_KEY with --judge_backend anthropic
python evaluation/eval_pkr.py --predictions evaluation/predictions.jsonl
```

`eval_answer.py` reports answer accuracy. `eval_pkr.py` reports Presence, Correctness and
AxisScore for each axis, plus the mean TraceScore. The evaluation guide documents the
exact judging protocol this script implements.

## Repository layout

```
openmedreason/    dataset loading, prompt and chat formatting (shared by SFT, GRPO, eval)
train/SFT/        build_dataset.py · train.py · sh_train.sh · export_sft_checkpoint.py
train/GRPO/       train_grpo.py · rewards.py
evaluation/       generate.py · eval_answer.py · eval_pkr.py · judge.py
tests/            unit tests (CPU only)
```

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## License

The code is released under the [Apache License 2.0](LICENSE). The
[OpenMedReason dataset](https://huggingface.co/datasets/neginb/OpenMedReason) is released
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

```bibtex
@article{baghbanzadeh2026openmedreason,
  title   = {OpenMedReason: Scientific Reasoning Supervision for Medical Vision-Language Models},
  author  = {Baghbanzadeh, Negin and Sarkar, Pritam and Colacci, Michael and
             Badawi, Abeer and Fallahpour, Adibvafa and Afkanpour, Arash and
             Sigal, Leonid and Etemad, Ali and Dolatabadi, Elham},
  journal = {arXiv preprint arXiv:2606.12169},
  year    = {2026}
}
```
