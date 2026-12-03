"""PKR (Perception / Knowledge / Rationale) rubric evaluation.

Scores each prediction against the rubric *units* shipped with the OpenMedReason
test split (OpenMedReason-Bench, arXiv:2606.12169), under three axes. For every
unit, an LLM judge (judge.py) answers the unit's ``presence_question`` yes/no
against the model's ``prediction`` text and, for units judged present, its
``correctness_question``. The judge sees neither the image nor the case question.
Per axis a:

    Presence_a    = (# units judged present) / (# units in a)
    Correctness_a = (# present units judged correct) / (# present units), 0.0 if none present
    AxisScore_a   = Presence_a * Correctness_a
    TraceScore    = mean of AxisScore over the axes that have units

This is a simplified, binary-probe variant of the paper's protocol (which uses
graded presence/correctness labels and judges perception against the image), so
its numbers are not directly comparable to the paper's. Reports the dataset means
for each axis and the mean TraceScore. (Plain final-answer accuracy lives in
eval_answer.py.)
"""

import argparse
import json
from statistics import mean

from judge import Judge

AXES = ("perception", "knowledge", "rationale")


def score_example(judged: dict) -> tuple[dict, float]:
    """Aggregate one example's judged units into per-axis scores + TraceScore.

    ``judged`` maps each axis to a list of ``{"present": bool, "correct": bool}``.
    Axes with no units are skipped; TraceScore is the mean AxisScore over the
    axes that have units (0.0 if the example has none). Pure — unit-tested.
    """
    axis_scores = {}
    for axis in AXES:
        units = judged.get(axis) or []
        if not units:
            continue
        present = [u for u in units if u["present"]]
        presence = len(present) / len(units)
        correctness = (sum(1 for u in present if u["correct"]) / len(present)) if present else 0.0
        axis_scores[axis] = {"presence": presence, "correctness": correctness, "score": presence * correctness}
    trace_score = mean(a["score"] for a in axis_scores.values()) if axis_scores else 0.0
    return axis_scores, trace_score


def _judge_example(judge: Judge, record: dict) -> dict:
    """Run the judge over one example's rubric units -> {axis: [{present, correct}]}."""
    trace = record.get("prediction", "")
    rubrics = record.get("rubrics", {})
    judged = {}
    for axis in AXES:
        units = rubrics.get(axis) or []
        present_flags = judge.ask_batch([(u.get("presence_question", ""), trace) for u in units])
        results = []
        for unit, present in zip(units, present_flags, strict=False):
            correct = judge.ask(unit.get("correctness_question", ""), trace) if present else False
            results.append({"present": present, "correct": correct})
        judged[axis] = results
    return judged


def main() -> None:
    p = argparse.ArgumentParser(description="PKR rubric evaluation of test predictions.")
    p.add_argument("--predictions", default="evaluation/predictions.jsonl")
    p.add_argument("--judge_backend", default="openai", choices=["openai", "anthropic"])
    p.add_argument("--judge_model", default=None, help="Override the judge model id.")
    p.add_argument("--max_workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="Only score the first N examples (debug).")
    args = p.parse_args()

    judge = Judge(backend=args.judge_backend, model=args.judge_model, max_workers=args.max_workers)

    records = []
    with open(args.predictions, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.limit:
        records = records[: args.limit]

    per_axis = {a: {"presence": [], "correctness": [], "score": []} for a in AXES}
    trace_scores = []
    for i, record in enumerate(records):
        axis_scores, trace_score = score_example(_judge_example(judge, record))
        trace_scores.append(trace_score)
        for axis, s in axis_scores.items():
            per_axis[axis]["presence"].append(s["presence"])
            per_axis[axis]["correctness"].append(s["correctness"])
            per_axis[axis]["score"].append(s["score"])
        if (i + 1) % 25 == 0:
            print(f"  judged {i + 1}/{len(records)}")

    def _mean(xs: list) -> float:
        return mean(xs) if xs else 0.0

    print("\n=== PKR evaluation ===")
    print(f"{'Axis':<12}{'Presence':>12}{'Correctness':>14}{'AxisScore':>12}")
    for axis in AXES:
        cols = per_axis[axis]
        pres, corr, sc = _mean(cols["presence"]), _mean(cols["correctness"]), _mean(cols["score"])
        print(f"{axis:<12}{pres:>12.4f}{corr:>14.4f}{sc:>12.4f}")
    print(f"\nTraceScore (mean over axes, {len(records)} examples): {_mean(trace_scores):.4f}")
    if judge.failures:
        print(f"WARNING: {judge.failures} judge calls failed after retries and were scored 'no'.")


if __name__ == "__main__":
    main()
