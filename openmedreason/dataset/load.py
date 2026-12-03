import json
import logging
import os

from openmedreason.dataset.format import _remap_path, format_as_conversation

logger = logging.getLogger(__name__)

# Training allowlist. When passed to ``load_vision_dataset`` via
# ``include_sources``, ONLY samples whose ``source`` is in this set are kept;
# every other source is dropped. This is the single
# source filter — there is no separate exclude list.
#
# Edit this set to change the training mix; set ``include_sources=None`` in the
# ``load_vision_dataset`` call to train on every source in the dataset file.
SFT_INCLUDE_SOURCES: frozenset[str] = frozenset(
    {
        "openmed",
    }
)


def _is_included_source(source: str | None, include_sources: frozenset[str] | None) -> bool:
    """Return True when a sample source passes the optional allowlist.

    When ``include_sources`` is None/empty, every source is accepted.
    Otherwise only exact matches are kept.
    """
    if not include_sources:
        return True
    src = (source or "").strip()
    return src in include_sources


def _extract_image_paths(sample: dict) -> list[str]:
    """Return normalized image paths from ``image`` or ``images`` fields."""
    if "images" in sample and sample["images"] is not None:
        raw = sample["images"]
    else:
        raw = sample.get("image")

    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, list):
        return [p for p in raw if isinstance(p, str) and p.strip()]
    return []


def _has_valid_images(sample: dict) -> bool:
    paths = _extract_image_paths(sample)
    return bool(paths) and all(os.path.exists(_remap_path(p)) for p in paths)


class VisionDataset:
    """Map-style dataset over already-loaded records; each sample's images are
    opened and it is converted to the Unsloth chat format on access. Works with
    ``torch.utils.data.DataLoader`` (any object with ``__len__``/``__getitem__``)."""

    def __init__(self, samples: list[dict], enable_reasoning: bool = True) -> None:
        self.samples = samples
        self.enable_reasoning = enable_reasoning

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return format_as_conversation(
            self.samples[idx],
            enable_reasoning=self.enable_reasoning,
        )


def _load_records(dataset_path: str) -> list[dict]:
    """Read a JSON array (.json) or one-record-per-line JSONL (.jsonl) file."""
    is_jsonl = dataset_path.lower().endswith(".jsonl")
    with open(dataset_path) as f:
        if is_jsonl:
            records: list[dict] = []
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSONL at {dataset_path}:{line_num}: {exc}") from exc
            return records
        loaded: list[dict] = json.load(f)
        return loaded


def load_vision_dataset(
    dataset_path: str,
    enable_reasoning: bool = True,
    include_sources: frozenset[str] | None = None,
) -> "VisionDataset":
    """
    Load a local JSON / JSONL dataset as a training set.

    Args:
        dataset_path: Path to a ``.json`` (single JSON array) or ``.jsonl`` file
            (one JSON record per line) with the pre-built conversation dataset.
        enable_reasoning: If True, include <think>...</think> reasoning in the
            assistant turn. If False, only the final answer is used.
        include_sources: If set, KEEP only samples whose ``source`` is in this set;
            every other source is dropped. This is the sole source filter. Use it
            to whitelist a narrow training mix (e.g. ``SFT_INCLUDE_SOURCES``).

    Samples without an image path, or whose image file does not exist (after
    ``OPENMEDREASON_PATH_REMAPS`` rewriting), are dropped with a warning.

    Returns:
        A VisionDataset instance.
    """
    data = _load_records(dataset_path)

    total = len(data)
    if include_sources:
        data = [s for s in data if _is_included_source(s.get("source"), include_sources)]
        kept = len(data)
        logger.info(
            "Kept %d/%d samples by include_sources allowlist (%d sources: %s)",
            kept,
            total,
            len(include_sources),
            sorted(include_sources),
        )
        total = kept

    filtered = [s for s in data if _has_valid_images(s)]
    dropped = total - len(filtered)
    if dropped:
        logger.warning(
            "Dropped %d/%d samples with missing/invalid image paths from %s",
            dropped,
            total,
            dataset_path,
        )
    logger.info("Loaded %d valid training samples from %s", len(filtered), dataset_path)

    return VisionDataset(filtered, enable_reasoning=enable_reasoning)
