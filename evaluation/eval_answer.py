"""Final-answer accuracy on the OpenMedReason test split.

Reads ``predictions.jsonl`` (from generate.py), extracts the content of the
model's last ``<answer>…</answer>`` block (tags matched case-insensitively), and
compares it to the gold label after canonicalization. ``canonical`` is the same
rule as the GRPO correctness reward's ``answer_canonical`` (train/GRPO/rewards.py):
last ``\\boxed{}`` payload if present, else lowercased, whitespace-collapsed,
trailing period dropped. Unlike the reward, which only credits an output with
exactly one ``<answer>`` block, this uses the last block when there are several.
"""

import argparse
import json
import re

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\s*\{(.*?)\}", re.DOTALL)


def extract_answer(text: str) -> str:
    """Content of the last ``<answer>…</answer>`` block, else ``""``."""
    matches = _ANSWER_RE.findall(text or "")
    return matches[-1].strip() if matches else ""


def canonical(text: str) -> str:
    """Canonical comparison key: boxed payload if present, else normalized body."""
    text = (text or "").strip()
    if not text:
        return ""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        text = boxed[-1]
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")


def main() -> None:
    p = argparse.ArgumentParser(description="Final-answer accuracy on test predictions.")
    p.add_argument("--predictions", default="evaluation/predictions.jsonl")
    args = p.parse_args()

    total = correct = no_answer = 0
    with open(args.predictions, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total += 1
            pred = extract_answer(rec.get("prediction", ""))
            if not pred:
                no_answer += 1
            if pred and canonical(pred) == canonical(rec.get("gold_answer", "")):
                correct += 1

    acc = correct / total if total else 0.0
    print(f"Examples:         {total}")
    print(f"Correct:          {correct}")
    print(f"No <answer> tag:  {no_answer}")
    print(f"Answer accuracy:  {acc:.4f}")


if __name__ == "__main__":
    main()
