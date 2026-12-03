import os
import re
from pathlib import Path

from PIL import Image

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_VISION_MARKER_RE = re.compile(r"<\|(?:image_pad|video_pad|vision_start|vision_end|image|video)\|>|<image>|<video>")

# Appended to every question at SFT, GRPO and evaluation time, so the model is
# trained, rewarded and evaluated on one prompt format.
ANSWER_FORMAT_INSTRUCTION = (
    "First give your reasoning between <think> and </think>, then the final "
    "answer (the option letter only, e.g. A, B, C, D) between <answer> and </answer>."
)


def build_user_prompt(question: str) -> str:
    """User-turn text shared by SFT, GRPO and evaluation.

    Strips literal vision placeholders (``<image>``, ``<|image_pad|>``, ...) — the
    chat template is the only source of image tokens — keeps the line breaks
    (options sit on their own lines) and appends ``ANSWER_FORMAT_INSTRUCTION``.
    """
    text = _VISION_MARKER_RE.sub(" ", question or "")
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()).strip()
    return f"{text}\n\n{ANSWER_FORMAT_INSTRUCTION}"


def _parse_inline_reasoning(text: str) -> tuple[str, str]:
    """Split a combined ``<think>…</think>…<answer>…</answer>`` string.

    Returns (reasoning, answer).  If the tags are absent, reasoning is
    empty and the full text is returned as the answer.
    """
    think_m = _THINK_RE.search(text)
    if not think_m:
        return "", text.strip()

    reasoning = think_m.group(1).strip()

    answer_m = _ANSWER_RE.search(text)
    if answer_m:
        answer = answer_m.group(1).strip()
    else:
        answer = text[think_m.end() :].strip()

    return reasoning, answer


def _load_path_remaps() -> list[tuple[str, str]]:
    """Build the image-path remap table from the environment.

    Datasets built on one machine may store absolute image paths that don't
    exist on another. Set ``OPENMEDREASON_PATH_REMAPS`` to a comma-separated list of
    ``old_prefix=new_prefix`` pairs to rewrite those prefixes at load time, e.g.::

        export OPENMEDREASON_PATH_REMAPS="/old/data/=/mnt/data/,/old/imgs/=/mnt/imgs/"

    Defaults to no remapping (paths are used verbatim).
    """
    raw = os.environ.get("OPENMEDREASON_PATH_REMAPS", "").strip()
    remaps: list[tuple[str, str]] = []
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        old, sep, new = pair.partition("=")
        if sep and old:
            remaps.append((old, new))
    return remaps


_PATH_REMAPS: list[tuple[str, str]] = _load_path_remaps()


def _remap_path(path: str) -> str:
    """Rewrite configured absolute prefixes to the current mount point."""
    for old_prefix, new_prefix in _PATH_REMAPS:
        if path.startswith(old_prefix):
            return new_prefix + path[len(old_prefix) :]
    return path


def _open_image_rgb(value) -> Image.Image:
    """
    Open one image as RGB from a path/PIL image.

    Uses an explicit file handle for string paths so worker processes do not
    rely on PIL's path detection internals.
    """
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if isinstance(value, str | Path):
        path = _remap_path(str(value))
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")

    raise TypeError(f"Unsupported image value type: {type(value)}")


def _load_images_field(sample: dict) -> list[Image.Image]:
    """
    Resolve image paths from a sample. Prefer ``images`` (list); fall back to ``image`` (str).

    Returns an empty list for text-only samples (missing field, ``None``, empty
    string, or empty list). The caller decides whether that's allowed.

    JSON examples:

    Single image (either form):
        "image": "/abs/a.jpg"
        "images": ["/abs/a.jpg"]

    Multiple images (ordered left‑to‑right in the user turn):
        "images": ["/abs/first.jpg", "/abs/second.jpg"]

    Text-only:
        "image": ""    or no image/images field at all
    """
    paths: list[str]
    if "images" in sample and sample["images"] is not None:
        raw = sample["images"]
        if isinstance(raw, str):
            paths = [raw] if raw.strip() else []
        elif isinstance(raw, list):
            paths = [p for p in raw if isinstance(p, str) and p.strip()]
        else:
            raise TypeError(f'"images" must be str or list[str], got {type(raw)}')
    elif "image" in sample and sample["image"] is not None:
        raw = sample["image"]
        if isinstance(raw, str):
            paths = [raw] if raw.strip() else []
        elif isinstance(raw, list):
            paths = [p for p in raw if isinstance(p, str) and p.strip()]
        else:
            raise TypeError(f'"image" must be str or list[str], got {type(raw)}')
    else:
        paths = []

    if not paths:
        return []

    return [_open_image_rgb(p) for p in paths]


def format_as_conversation(sample: dict, enable_reasoning: bool = True) -> dict:
    """
    Convert a sample from the pre-built JSON dataset into the chat format
    expected by Unsloth's UnslothVisionDataCollator.

    Input JSON schema per sample (as written by ``train/SFT/build_dataset.py``):
        {
            "id": "...",
            "image": "path/to/image.jpg",
            "conversations": [
                {"from": "human", "value": "<image>\nQuestion text..."},
                {"from": "gpt", "value": "<think>...</think>\n<answer>X</answer>"}
            ]
        }

    The gpt turn may instead carry the reasoning in a separate field,
    ``{"from": "gpt", "reasoning": "...", "value": "answer"}``, in which case both
    fields are used verbatim. Otherwise ``value`` is split with
    ``_parse_inline_reasoning``: the reasoning is the text inside ``<think>…</think>``
    and the answer is the text inside ``<answer>…</answer>``, falling back to
    whatever follows ``</think>``.

    Image paths are absolute or relative to the working directory (after
    ``OPENMEDREASON_PATH_REMAPS`` rewriting). Multi-image samples use ``images``
    (recommended) or ``image`` as a list of paths; images are ordered first path =
    first vision slot in the user message, then the question text. The user text
    is ``build_user_prompt(question)``: vision placeholders stripped and
    ``ANSWER_FORMAT_INSTRUCTION`` appended (the model uses the structured
    ``content`` image entries + the returned ``images`` list).

    When enable_reasoning is True and the sample has reasoning, the assistant
    text is::

        <think>
        {reasoning}
        </think>
        <answer>{answer}</answer>

    otherwise it is just ``<answer>{answer}</answer>``. This is the format the
    GRPO reward and the evaluation scripts parse. The tags are plain text for
    Qwen2.5-VL (its chat template has no special thinking handling).

    Returns ``{"messages": [user, assistant], "images": [PIL.Image (RGB), ...]}``.
    """
    pil_images = _load_images_field(sample)

    conversations = sample["conversations"]
    human_turn = next(c for c in conversations if c["from"] == "human")
    gpt_turn = next(c for c in conversations if c["from"] == "gpt")

    question = build_user_prompt(human_turn["value"])

    if "reasoning" in gpt_turn:
        reasoning = gpt_turn.get("reasoning", "")
        answer = gpt_turn.get("value", "")
    else:
        reasoning, answer = _parse_inline_reasoning(gpt_turn.get("value", ""))

    if enable_reasoning and reasoning:
        assistant_text = f"<think>\n{reasoning}\n</think>\n<answer>{answer}</answer>"
    else:
        assistant_text = f"<answer>{answer}</answer>"

    user_content: list[dict] = [{"type": "image"} for _ in pil_images]
    user_content.append({"type": "text", "text": question})

    messages = [
        {
            "role": "user",
            "content": user_content,
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": assistant_text},
            ],
        },
    ]

    return {"messages": messages, "images": pil_images}
