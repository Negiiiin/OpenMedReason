from helpers import load_module

fmt = load_module("openmedreason/dataset/format.py", "omr_format")


def test_parse_inline_reasoning_full():
    reasoning, answer = fmt._parse_inline_reasoning("<think>because</think>\n<answer>B</answer>")
    assert reasoning == "because"
    assert answer == "B"


def test_parse_inline_reasoning_no_tags():
    reasoning, answer = fmt._parse_inline_reasoning("just an answer")
    assert reasoning == ""
    assert answer == "just an answer"


def test_parse_inline_reasoning_think_only():
    reasoning, answer = fmt._parse_inline_reasoning("<think>steps</think>final text")
    assert reasoning == "steps"
    assert answer == "final text"


def test_load_path_remaps(monkeypatch):
    monkeypatch.setenv("OPENMEDREASON_PATH_REMAPS", "/old/=/new/, /a/=/b/")
    assert fmt._load_path_remaps() == [("/old/", "/new/"), ("/a/", "/b/")]


def test_load_path_remaps_empty(monkeypatch):
    monkeypatch.delenv("OPENMEDREASON_PATH_REMAPS", raising=False)
    assert fmt._load_path_remaps() == []


def test_remap_path(monkeypatch):
    monkeypatch.setattr(fmt, "_PATH_REMAPS", [("/old/", "/new/")])
    assert fmt._remap_path("/old/x/y.jpg") == "/new/x/y.jpg"
    assert fmt._remap_path("/keep/me.jpg") == "/keep/me.jpg"


def test_build_user_prompt_keeps_lines_and_appends_instruction():
    prompt = fmt.build_user_prompt("<image>\nWhat is shown?\n\nA. Yes\nB. No")
    assert prompt == "What is shown?\n\nA. Yes\nB. No\n\n" + fmt.ANSWER_FORMAT_INSTRUCTION
    assert "<image>" not in fmt.build_user_prompt("<|vision_start|><|image_pad|><|vision_end|>Q")


def test_format_as_conversation_target_keeps_answer_tags():
    sample = {
        "conversations": [
            {"from": "human", "value": "<image>\nQ?\nA. x\nB. y"},
            {"from": "gpt", "value": "<think>because</think>\n<answer>B</answer>"},
        ]
    }
    out = fmt.format_as_conversation(sample)
    assert out["images"] == []
    assert out["messages"][0]["content"][-1]["text"] == fmt.build_user_prompt("Q?\nA. x\nB. y")
    assert out["messages"][1]["content"][0]["text"] == "<think>\nbecause\n</think>\n<answer>B</answer>"
    answer_only = fmt.format_as_conversation(sample, enable_reasoning=False)
    assert answer_only["messages"][1]["content"][0]["text"] == "<answer>B</answer>"
