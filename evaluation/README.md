# Evaluation

Evaluates a model on the **test split** of
[`neginb/OpenMedReason`](https://huggingface.co/datasets/neginb/OpenMedReason)
(1,150 rows, loaded with `datasets.load_dataset`) with two metrics:

1. **Final-answer accuracy**: does the model's `<answer>` match the gold option letter?
2. **PKR**: LLM-judged coverage and correctness of the reasoning along **P**erception,
   **K**nowledge and **R**ationale, using the rubric units that ship with the test split
   (OpenMedReason-Bench, [arXiv:2606.12169](https://arxiv.org/abs/2606.12169)). The scoring
   here is a simplified, binary-probe variant of the paper's protocol (see
   [Differences from the paper](#differences-from-the-paper)), so its numbers are not
   directly comparable to the paper's.

| File | Role |
| --- | --- |
| `generate.py` | Run the model on the test split → `predictions.jsonl` (CUDA GPU; run once) |
| `eval_answer.py` | Metric 1: final-answer accuracy (stdlib only; no GPU or API) |
| `eval_pkr.py` | Metric 2: PKR rubric scoring (calls an LLM judge API) |
| `judge.py` | Yes/no LLM judge used by `eval_pkr.py` (OpenAI `gpt-5-mini` by default; Anthropic optional) |

Run the commands from the repo root: the default `--output` / `--predictions` path,
`evaluation/predictions.jsonl`, is relative to the working directory. Generation is the
expensive step; run it once, then score the same `predictions.jsonl` with either evaluator.

## 1. Generate predictions

Needs a CUDA GPU and the GPU stack (`pip install -e ".[train]"`).

```bash
python evaluation/generate.py \
    --adapter_path checkpoints/<run>/lora_adapter \
    --output       evaluation/predictions.jsonl
# GRPO adapter:  --adapter_path checkpoints/grpo/grpo_lora
# omit --adapter_path to evaluate the base model (--model_name)
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--adapter_path` | none | LoRA adapter directory (exported SFT adapter, or GRPO's `grpo_lora`), loaded with Unsloth's `FastVisionModel.from_pretrained`. If unset, `--model_name` is loaded. |
| `--model_name` | `unsloth/Qwen2.5-VL-7B-Instruct` | Model loaded when `--adapter_path` is unset |
| `--repo_id` | `neginb/OpenMedReason` | Dataset repo id (or local path) passed to `load_dataset` |
| `--split` | `test` | Dataset split |
| `--output` | `evaluation/predictions.jsonl` | Output file (overwritten) |
| `--max_seq_length` | `4096` | Unsloth `max_seq_length` |
| `--max_new_tokens` | `2048` | Generation budget per example |
| `--limit` | none | Only run the first N rows (debug) |

The model is loaded in bf16 (no 4-bit quantization). Each example is one user turn, the
image followed by `openmedreason.dataset.format.build_user_prompt(question)` — the
question plus an instruction to reason inside `<think>…</think>` and give the option
letter inside `<answer>…</answer>`, the same prompt SFT and GRPO train on — decoded
greedily (`do_sample=False`). The script writes one JSON record per line:

```
{"id": ..., "question": ..., "gold_answer": ..., "prediction": ..., "rubrics": {"perception": [...], "knowledge": [...], "rationale": [...]}}
```

- `id` is the row index in the split (the dataset has no `id` column).
- `prediction` is the full decoded model output.
- `rubrics` holds the row's rubric units as stored in the dataset (`unit_id`, `topic`,
  `claim`, `presence_question`, `correctness_question`, `source_quote`, `importance`).

Rows whose image cannot be decoded are skipped. On the test split that is 2 rows with
no embedded image (indices 371 and 1140), so a full run writes **1,148** records and
both evaluators' denominators are 1,148, not 1,150.

`HF_TOKEN` is passed to `load_dataset` if set (the dataset is public, so it is optional).
`load_dataset(..., split="test")` downloads and prepares the whole dataset, including the
~7 GB train split, before returning the test split.

## 2a. Final-answer accuracy

```bash
python evaluation/eval_answer.py --predictions evaluation/predictions.jsonl
```

For each record it takes the content of the last `<answer>…</answer>` block in
`prediction` (tags matched case-insensitively), canonicalizes it and `gold_answer`
(last `\boxed{…}` payload if present, else the whole text; lowercased,
whitespace-collapsed, trailing period dropped; the same canonicalization as the GRPO
correctness reward in `train/GRPO/rewards.py`), and counts exact matches. A missing or
empty `<answer>` never counts as correct. Unlike the reward, which only
credits an output with exactly one `<answer>` block, it uses the last block when there
are several. It prints the number of examples, the number correct, the number with no
(or an empty) `<answer>` block, and accuracy = correct / examples.

## 2b. PKR rubric evaluation

Needs the judge SDKs (`pip install -e ".[eval]"`) and an API key:

```bash
export OPENAI_API_KEY=...            # or ANTHROPIC_API_KEY with --judge_backend anthropic
python evaluation/eval_pkr.py \
    --predictions evaluation/predictions.jsonl \
    --judge_backend openai           # default; judge model gpt-5-mini
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--predictions` | `evaluation/predictions.jsonl` | Output of `generate.py` |
| `--judge_backend` | `openai` | `openai` or `anthropic` |
| `--judge_model` | backend default | `gpt-5-mini` (openai) or `claude-haiku-4-5` (anthropic) |
| `--max_workers` | `8` | Concurrent presence-probe calls per axis |
| `--limit` | none | Only score the first N records (smoke test) |

For each record and each axis (perception, knowledge, rationale):

1. The judge answers every unit's `presence_question` (one API call per unit, run
   concurrently).
2. For each unit judged present, the judge answers its `correctness_question` (one API
   call per present unit, run sequentially).

Each call sends the probe question and the record's `prediction` text only; the judge
sees neither the image nor the case question. It is told to reply `yes` or `no`, and a
reply whose first word is "yes" counts as yes. Rate-limit and transient API errors are
retried with exponential backoff by the SDK (up to 6 retries); a call that still fails is
printed and scored "no", and the number of such calls is reported after the score table.
A full test-split run
makes about 11.6k presence calls plus one correctness call per present unit.

Per record:

```
Presence_a    = (# units judged present) / (# units in axis a)
Correctness_a = (# present units judged correct) / (# present units)    (0.0 if none present)
AxisScore_a   = Presence_a × Correctness_a
TraceScore    = mean(AxisScore_a) over the axes with at least one unit  (0.0 if none)
```

The output table gives, per axis, the mean Presence, Correctness and AxisScore over the
records that have at least one unit on that axis (a record with no unit judged present
adds a Correctness of 0.0), followed by the mean TraceScore over all scored records.

### Differences from the paper

The paper's protocol (Appendix A.5.2) and the evaluation snippet on the dataset card
differ from `eval_pkr.py` in these ways:

- **Graded labels.** The judge gives each unit a presence label p ∈ {0, 1, 2} and a
  correctness label c ∈ {−1, 0, +1}; Presence_a = mean(p_i / 2) and Correctness_a =
  |{p_i ≥ 1 and c_i = +1}| / |{p_i ≥ 1}|. `eval_pkr.py` uses binary yes/no probes.
- **Judge input.** Perception correctness is judged against the image. In the dataset
  card's snippet, one judge call per axis scores all of that axis's units, sees the
  case question and the full response, and the perception call also gets the image.
  `eval_pkr.py` makes one call per probe and sends neither the image nor the question.
- **No present unit.** Correctness_a is not applicable when no unit on an axis is
  present. `eval_pkr.py` records 0.0, which lowers the reported per-axis Correctness mean.
  This does not change TraceScore, because Presence_a is 0 in that case.
- **TraceScore.** The paper averages over the three axes, (1/3)·Σ_a Presence_a ·
  Correctness_a. `eval_pkr.py` averages over the axes that have units. These differ only
  for test rows with an empty axis (rows 359 and 1141 have no rationale and no
  knowledge units, respectively).

> The PKR aggregation (`score_example`) is unit-tested in `tests/test_pkr.py`; only the
> judge calls need network access.

## Citation

PKR / OpenMedReason-Bench: [arXiv:2606.12169](https://arxiv.org/abs/2606.12169).
