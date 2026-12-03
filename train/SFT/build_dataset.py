#!/usr/bin/env python3
"""
Download the neginb/OpenMedReason train split, save its images to disk, and
write a materialized training JSON in the conversations format with
source="openmed".

By default this writes ``data/dataset.json`` (the file training reads) and
images to ``data/images/openmed/``. The output is written to a temp file and
atomically renamed, and the input is never mutated in place (unless
``--force``), so an interrupted run cannot corrupt your dataset. Images that
already exist on disk are not re-saved, so re-running is idempotent.

Output format (a single JSON array, one element per row of ``--split``):
    {
      "conversations": [
        {"from": "human", "value": "<image>\\nquestion"},
        {"from": "gpt",   "value": "<think>...</think>\\n<answer>X</answer>"}
      ],
      "image": "data/images/openmed/openmed_{split}_{index:06d}.jpg",
      "id":    "openmed::{index}",
      "source": "openmed"
    }

``index`` is the row's position within the loaded ``--split`` (so a slice such
as ``train[1000:2000]`` starts again at 0), ``{split}`` is ``--split`` with
non-alphanumerics replaced by ``_`` (e.g. ``train``, ``train_1000_2000``), rows
without an image get ``"image": ""`` (dropped at load time), and ``image`` is joined onto
``--images-dir`` exactly as given (relative paths resolve against the working
directory at training time — run from the repo root).

Examples:
    # Build the training file (the default):
    python train/SFT/build_dataset.py

    # Quick test on a small slice of a local snapshot of the dataset:
    python train/SFT/build_dataset.py --repo-id /path/to/OpenMedReason \\
        --split "train[:300]" --output data/dataset_small.json

    # Append openmed to an existing materialized dataset (writes a new file):
    python train/SFT/build_dataset.py \\
        --input  data/dataset.json \\
        --output data/dataset_with_openmed.json
"""

import argparse
import json
import os
import re
from pathlib import Path

from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image

from jsonio import iter_records

DEFAULT_REPO_ID = "neginb/OpenMedReason"
DEFAULT_SPLIT = "train"
DEFAULT_OUTPUT = "data/dataset.json"
DEFAULT_IMAGES_DIR = "data/images/openmed"


def save_jpeg(img: Image.Image, path: str, quality: int = 95) -> None:
    if img.mode in ("RGB", "L"):
        img.save(path, format="JPEG", quality=quality)
    elif img.mode in ("RGBA", "LA"):
        base = Image.new("RGB", img.size, (255, 255, 255))
        base.paste(img, mask=img.split()[-1])
        base.save(path, format="JPEG", quality=quality)
    else:
        img.convert("RGB").save(path, format="JPEG", quality=quality)


def row_to_record(row: dict, idx: int, img_path: str) -> dict:
    return {
        "conversations": [
            {"from": "human", "value": f"<image>\n{row['question']}"},
            # OpenMedReason's ``reasoning`` already contains the full
            # <think>...</think><answer>X</answer> trace.
            {"from": "gpt", "value": row["reasoning"]},
        ],
        "image": img_path,
        "id": f"openmed::{idx}",
        "source": "openmed",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Download neginb/OpenMedReason and write a materialized training JSON.")
    p.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help="Hugging Face dataset repo id, or a local directory holding a snapshot of it.",
    )
    p.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help='Split to convert; slice syntax works, e.g. "train[:300]".',
    )
    p.add_argument(
        "--input",
        default=None,
        help="Optional existing materialized JSON/JSONL to prepend before the openmed rows. "
        "Omit to write an openmed-only file.",
    )
    p.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output path, always written as a JSON array (atomically). Use a .json suffix: "
        "the loaders read .jsonl files as one record per line.",
    )
    p.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR, help="Directory to save decoded JPEG images.")
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Hugging Face datasets cache dir passed to load_dataset (default: the datasets "
        "library default, which honours $HF_DATASETS_CACHE / $HF_HOME).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Allow --output to equal --input (overwrite in place via atomic replace).",
    )
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN") or None

    output_path = Path(args.output)
    input_path = Path(args.input) if args.input else None
    if input_path and output_path.resolve() == input_path.resolve() and not args.force:
        raise SystemExit(
            "--output equals --input; pass --force to overwrite in place "
            "(a temp file is used, so the original survives a crash)."
        )

    os.makedirs(args.images_dir, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.repo_id} ({args.split}) ...")
    ds = load_dataset(args.repo_id, split=args.split, token=token, cache_dir=args.cache_dir)
    # Decode images ourselves: a few rows carry no image bytes (only a dangling
    # relative filename), which the default decoder would try to open and crash on.
    ds = ds.cast_column("image", HFImage(decode=False))
    decode_image = HFImage().decode_example
    # Image names carry the split so different splits/slices never share files.
    split_tag = re.sub(r"[^A-Za-z0-9]+", "_", args.split).strip("_")
    n = len(ds)
    print(f"  {n:,} rows")

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    written = 0
    with tmp_path.open("w", encoding="utf-8") as out:
        out.write("[\n")
        first = True

        if input_path:
            print(f"Copying existing records from {input_path} ...")
            for rec in iter_records(input_path):
                if not first:
                    out.write(",\n")
                out.write(json.dumps(rec, ensure_ascii=False))
                first = False
                written += 1
                if written % 50_000 == 0:
                    print(f"  copied {written:,} existing records")

        print("Converting openmed rows (saving images) ...")
        for i, row in enumerate(ds):
            img_path = os.path.join(args.images_dir, f"openmed_{split_tag}_{i:06d}.jpg")
            if not os.path.exists(img_path):
                raw = row.get("image")
                if raw is not None and raw.get("bytes") is not None:
                    save_jpeg(decode_image(raw), img_path)
                else:
                    img_path = ""  # no image: dropped (with a warning) at load time
            rec = row_to_record(row, i, img_path)
            if not first:
                out.write(",\n")
            out.write(json.dumps(rec, ensure_ascii=False))
            first = False
            written += 1
            if (i + 1) % 10_000 == 0:
                print(f"  converted {i + 1:,} / {n:,}")

        out.write("\n]\n")

    os.replace(tmp_path, output_path)
    print(f"\nDone. Wrote {written:,} records ({n:,} openmed) to {output_path}")


if __name__ == "__main__":
    main()
