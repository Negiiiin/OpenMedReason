from helpers import load_module

rewards = load_module("train/GRPO/rewards.py", "grpo_rewards")


def test_extract_answer_takes_last():
    assert rewards.extract_answer("<answer>A</answer> x <answer>C</answer>") == "C"
    assert rewards.extract_answer("no tags") == ""


def test_answer_canonical_boxed_and_plain():
    assert rewards.answer_canonical("\\boxed{B}") == "b"
    assert rewards.answer_canonical(" A. ") == "a"
    assert rewards.answer_canonical("") == ""


def test_formatting_reward_well_formed():
    assert rewards.formatting_reward_func(None, ["<think>r</think>\n<answer>B</answer>"]) == [2.0]


def test_formatting_reward_plain_repeat_unclosed():
    completions = [
        "no tags here",  # 0.0
        "<think>a</think><think>b</think><answer>C</answer>",  # -2 (double think) +1 (answer) = -1.0
        "<think>oops <answer>B</answer>",  # +1 (answer) -1 (unclosed think) = 0.0
    ]
    assert rewards.formatting_reward_func(None, completions) == [0.0, -1.0, 0.0]


def test_formatting_reward_order_repeat_truncated():
    completions = [
        "<answer>B</answer><think>r</think>",  # +1 +1 -2 (answer before </think>) = 0.0
        "<think>r</think><answer>A</answer><answer>A</answer>",  # +1 (think) -2 (double answer) = -1.0
        "<think>r</think><answer>B",  # +1 (think) -1 (unclosed answer) = 0.0
        "<think>r",  # -1 (unclosed think)
    ]
    assert rewards.formatting_reward_func(None, completions) == [0.0, -1.0, 0.0, -1.0]


def test_correctness_reward_scores():
    completions = [
        "<answer>B</answer>",  # exact → 2.0
        "<answer>a.</answer>",  # normalizes to 'a' == 'A' → 2.0
        "<answer>D</answer>",  # wrong → 0.0
        "<answer>A</answer><answer>B</answer>",  # two blocks → not verifiable → 0.0
    ]
    gold = ["B", "A", "C", "A"]
    assert rewards.correctness_reward_func(None, completions, gold) == [2.0, 2.0, 0.0, 0.0]


def test_correctness_reward_boxed_no_partial_credit():
    completions = [
        "<think>r</think><answer>\\boxed{C}</answer>",  # boxed payload 'c' == 'c' → 2.0
        "<answer>A. Right-dominant</answer>",  # option text appended → no partial credit → 0.0
        "<think>r</think> C",  # no <answer> block → 0.0
    ]
    assert rewards.correctness_reward_func(None, completions, ["C", "A", "C"]) == [2.0, 0.0, 0.0]


def test_correctness_reward_conversational_format():
    completions = [[{"role": "assistant", "content": "<answer>B</answer>"}]]
    assert rewards.correctness_reward_func(None, completions, ["B"]) == [2.0]


def test_answer_canonical_boxed_is_normalized():
    assert rewards.answer_canonical("\\boxed{ A. }") == "a"
    assert rewards.correctness_reward_func(None, ["<answer>\\boxed{A.}</answer>"], ["A"]) == [2.0]
