# isort: skip_file  — unsloth MUST be imported after the AMD-suppression setup
# below; do not let isort reorder imports in this file.
"""Run a trained model on the OpenMedReason test split -> predictions.jsonl.

Loads the test split from Hugging Face (neginb/OpenMedReason, split='test'),
generates a <think>/<answer> trace per example with greedy decoding, and writes
one JSON record per line for the evaluators (eval_answer.py, eval_pkr.py).
Rows whose image cannot be decoded are skipped. Generation is the expensive GPU
step — run it once, then score the output as many ways as you like.

Each output record:
    {"id", "question", "gold_answer", "prediction", "rubrics": {perception, knowledge, rationale}}
``id`` is the row's ``id`` column if the dataset has one, otherwise its row
index in the split (the OpenMedReason test split has no ``id`` column).
"""

import argparse
import json
import os
import shutil as _shutil

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Suppress AMD/ROCm detection so Unsloth takes the CUDA path (mirrors ../train/SFT/train.py).
_real_path_exists = os.path.exists
_real_shutil_which = _shutil.which
os.path.exists = lambda p: False if p == "/dev/kfd" else _real_path_exists(p)
_shutil.which = lambda cmd, *a, **kw: (None if cmd in ("rocminfo", "rocm-smi", "hipcc") else _real_shutil_which(cmd, *a, **kw))
_saved_amd_env = {k: os.environ.pop(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}

from unsloth import FastVisionModel  # noqa: E402

os.path.exists = _real_path_exists
_shutil.which = _real_shutil_which
os.environ.update(_saved_amd_env)

import torch  # noqa: E402
from datasets import Image, load_dataset  # noqa: E402

from openmedreason.dataset.format import build_user_prompt  # noqa: E402

RUBRIC_AXES = ("perception", "knowledge", "rationale")


def _to_units(value) -> list:
    """Normalize a rubric axis to a list of unit dicts.

    With ``datasets>=4`` the rubric columns (``List`` of structs) already come
    back as a list of dicts and are returned unchanged. A columnar dict-of-lists
    (how older ``Sequence``-of-struct features are returned) is transposed so
    each unit is one dict.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        keys = list(value.keys())
        length = len(value[keys[0]]) if keys else 0
        return [{k: value[k][i] for k in keys} for i in range(length)]
    return []


def build_messages(question: str) -> list:
    # Same prompt as SFT and GRPO (openmedreason.dataset.format.build_user_prompt).
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_user_prompt(question)}]}]


def main() -> None:
    p = argparse.ArgumentParser(description="Generate model predictions on the OpenMedReason test split.")
    p.add_argument("--adapter_path", default=None, help="SFT/GRPO LoRA adapter dir (records its base). Falls back to --model_name.")
    p.add_argument("--model_name", default="unsloth/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--repo_id", default="neginb/OpenMedReason")
    p.add_argument("--split", default="test")
    p.add_argument("--output", default="evaluation/predictions.jsonl")
    p.add_argument("--max_seq_length", type=int, default=4096)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None, help="Only run the first N examples (debug).")
    args = p.parse_args()

    model_src = args.adapter_path or args.model_name
    print(f"Loading model: {model_src}")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_src, max_seq_length=args.max_seq_length, load_in_4bit=False, dtype=torch.bfloat16
    )
    FastVisionModel.for_inference(model)

    print(f"Loading {args.repo_id} [{args.split}] ...")
    ds = load_dataset(args.repo_id, split=args.split, token=os.environ.get("HF_TOKEN"))
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    # Decode images per row (below): a row with no embedded image bytes (only a
    # file name that does not exist locally) would otherwise raise
    # FileNotFoundError while iterating, instead of being skipped.
    ds = ds.cast_column("image", Image(decode=False))
    print(f"  {len(ds)} examples")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    written = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for i, row in enumerate(ds):
            try:
                image = Image().decode_example(row["image"]) if row.get("image") is not None else None
            except FileNotFoundError:
                image = None
            if image is None:
                continue
            question = row.get("question", "")
            input_text = tokenizer.apply_chat_template(build_messages(question), add_generation_prompt=True)
            inputs = tokenizer(image.convert("RGB"), input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
            prediction = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

            record = {
                "id": str(row.get("id", i)),
                "question": question,
                "gold_answer": str(row.get("answer", "")),
                "prediction": prediction,
                "rubrics": {axis: _to_units(row.get(axis)) for axis in RUBRIC_AXES},
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            written += 1
            if written % 50 == 0:
                print(f"  generated {written}/{len(ds)}")

    print(f"Wrote {written} predictions to {args.output}")


if __name__ == "__main__":
    main()
