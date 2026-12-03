from helpers import load_module

pkr = load_module("evaluation/eval_pkr.py", "eval_pkr")


def test_score_example_full():
    judged = {
        "perception": [{"present": True, "correct": True}, {"present": True, "correct": False}],
        "knowledge": [{"present": True, "correct": True}],
        "rationale": [{"present": False, "correct": False}],
    }
    axis, trace = pkr.score_example(judged)
    # perception: presence 1.0, correctness 0.5 -> score 0.5
    assert axis["perception"] == {"presence": 1.0, "correctness": 0.5, "score": 0.5}
    assert axis["knowledge"]["score"] == 1.0
    # rationale: nothing present -> presence 0.0, correctness 0.0, score 0.0
    assert axis["rationale"]["score"] == 0.0
    # TraceScore = mean(0.5, 1.0, 0.0)
    assert abs(trace - 0.5) < 1e-9


def test_score_example_empty_axis_skipped():
    judged = {"perception": [{"present": True, "correct": True}], "knowledge": [], "rationale": []}
    axis, trace = pkr.score_example(judged)
    assert set(axis) == {"perception"}
    assert trace == 1.0


def test_score_example_no_units():
    axis, trace = pkr.score_example({"perception": [], "knowledge": [], "rationale": []})
    assert axis == {}
    assert trace == 0.0


def test_score_example_present_none_correct():
    judged = {"perception": [{"present": True, "correct": False}, {"present": False, "correct": False}]}
    axis, trace = pkr.score_example(judged)
    # presence 1/2 = 0.5, correctness 0/1 = 0.0 -> score 0.0
    assert axis["perception"]["presence"] == 0.5
    assert axis["perception"]["correctness"] == 0.0
    assert trace == 0.0
