import json

from helpers import load_module

judge = load_module("evaluation/judge.py", "omr_judge")
eval_answer = load_module("evaluation/eval_answer.py", "omr_eval_answer")


def test_parse_yes_uses_first_word():
    assert judge._parse_yes("Yes.") is True
    assert judge._parse_yes("  yes") is True
    assert judge._parse_yes("no, not yes") is False
    assert judge._parse_yes("") is False


def test_judge_counts_failures():
    j = judge.Judge(backend="openai")

    def boom(prompt, model):
        raise RuntimeError("rate limited")

    j._call = boom
    assert j.ask_batch([("q1", "t"), ("q2", "t")]) == [False, False]
    assert j.failures == 2


def test_eval_answer_canonical_and_empty(tmp_path, capsys, monkeypatch):
    assert eval_answer.canonical("\\boxed{ B. }") == "b"
    preds = tmp_path / "p.jsonl"
    rows = [
        {"prediction": "<think>x</think><answer>B</answer>", "gold_answer": "B"},
        {"prediction": "no tags", "gold_answer": ""},
    ]
    preds.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr("sys.argv", ["eval_answer.py", "--predictions", str(preds)])
    eval_answer.main()
    out = capsys.readouterr().out
    assert "Correct:          1" in out
