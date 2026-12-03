"""Reward functions for GRPO.

Two verifiable rewards shape the policy:

* ``correctness_reward_func`` — the real objective: **+2.0** only when the
  model's ``<answer>`` canonically matches the gold label (exact match, no
  partial credit).
* ``formatting_reward_func`` — keeps output well-formed so the answer stays
  extractable and generations don't degenerate.

Kept stdlib-only (just ``re`` / ``os``) so it imports and unit-tests without a
GPU or the ML stack; ``train_grpo.py`` imports these.
"""

import os
import re

THINK_START = "<think>"
THINK_END = "</think>"
ANSWER_START = "<answer>"
ANSWER_END = "</answer>"

_THINK_BLOCK_RE = re.compile(rf"{re.escape(THINK_START)}.*?{re.escape(THINK_END)}", re.DOTALL)
_ANSWER_BLOCK_RE = re.compile(rf"{re.escape(ANSWER_START)}(.*?){re.escape(ANSWER_END)}", re.DOTALL)
_BOXED_CAPTURE_RE = re.compile(r"\\boxed\s*\{(.*?)\}", re.DOTALL)

# Set GRPO_DEBUG_REWARDS=1 to print the gold/model answer keys for row 0 of each
# correctness-reward call (handy when a run's reward stays flat).
_DEBUG = os.environ.get("GRPO_DEBUG_REWARDS", "") not in ("", "0", "false", "False")


def _completion_text(completion) -> str:
    """TRL passes plain strings (text mode) or message lists (conversational)."""
    if isinstance(completion, list):
        return str(completion[0]["content"]) if completion else ""
    return str(completion)


def _normalize_answer(text: str) -> str:
    """Trim, lowercase, collapse whitespace, drop a trailing period."""
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text.rstrip(".")


def answer_canonical(text: str) -> str:
    """Canonical form compared for correctness (exact equality).

    If any ``\\boxed{...}`` appears, use the **last** inner payload; otherwise
    normalize the whole ``<answer>`` body. Reference and model answers are run
    through this identically, so ``A``, ``A.``, ``a`` and ``\\boxed{A}`` all match.
    """
    text = (text or "").strip()
    if not text:
        return ""
    boxed = _BOXED_CAPTURE_RE.findall(text)
    if boxed:
        return _normalize_answer(str(boxed[-1]))
    return _normalize_answer(text)


def extract_answer(text: str) -> str:
    """Return the content of the last ``<answer>…</answer>`` block, else ``""``.

    Not used by the rewards below (``correctness_reward_func`` scores only
    completions with exactly one ``<answer>`` block).
    """
    matches = _ANSWER_BLOCK_RE.findall(text or "")
    return str(matches[-1]).strip() if matches else ""


def formatting_reward_func(prompts, completions, **kwargs) -> list[float]:
    """Reward well-formed ``<think>…</think>`` + ``<answer>…</answer>`` output.

    +1.0  exactly one ``<think>`` block   |  −2.0  if repeated (degenerate loop)
    +1.0  exactly one ``<answer>`` block  |  −2.0  if repeated
    −2.0  if ``<answer>`` opens before ``</think>`` closes (wrong order; checked
          only when both a complete think and a complete answer block exist)
    −1.0  per unclosed tag: ``<think>`` with no ``</think>`` anywhere, and the
          same for ``<answer>`` (typically a generation truncated at max length)

    The terms add up (best case +2.0).
    """
    scores = []
    for completion in completions:
        text = _completion_text(completion) or ""
        score = 0.0

        n_think = len(_THINK_BLOCK_RE.findall(text))
        n_answer = len(_ANSWER_BLOCK_RE.findall(text))

        if n_think == 1:
            score += 1.0
        elif n_think > 1:
            score -= 2.0

        if n_answer == 1:
            score += 1.0
        elif n_answer > 1:
            score -= 2.0

        if n_think >= 1 and n_answer >= 1 and text.find(THINK_END) > text.find(ANSWER_START):
            score -= 2.0

        if THINK_START in text and THINK_END not in text:
            score -= 1.0
        if ANSWER_START in text and ANSWER_END not in text:
            score -= 1.0

        scores.append(score)
    return scores


def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    """+2.0 iff the model emits exactly one ``<answer>`` that matches the gold label.

    ``answer`` is the gold column TRL forwards from the dataset. Both sides are
    canonicalized (boxed payload or normalized body) before an exact comparison.
    """
    texts = [_completion_text(c) or "" for c in completions]
    extracted = [_ANSWER_BLOCK_RE.findall(t) for t in texts]

    if _DEBUG and extracted:
        model_key = answer_canonical(extracted[0][0]) if extracted[0] else "<none>"
        gold_key = answer_canonical(answer[0])
        print(f"[correctness] gold={gold_key!r} model={model_key!r} match={gold_key == model_key}", flush=True)

    scores = []
    for found, gold in zip(extracted, answer, strict=False):
        if len(found) != 1:
            scores.append(0.0)  # zero or multiple <answer> blocks → not verifiable
        elif answer_canonical(found[0]) == answer_canonical(gold):
            scores.append(2.0)
        else:
            scores.append(0.0)
    return scores
