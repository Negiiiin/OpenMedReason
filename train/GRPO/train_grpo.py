# isort: skip_file  — unsloth/torch MUST be imported after the AMD-suppression
# setup below; do not let isort reorder imports in this file.
"""GRPO (Group Relative Policy Optimization) fine-tuning for medical VQA.

Resumes from the SFT LoRA adapter (../SFT/export_sft_checkpoint.py) and optimizes
it against verifiable <think>/<answer> rewards (see rewards.py) on the GRPO data
subset. Built for Qwen2.5-VL-7B via Unsloth + TRL, with the stability fixes that
keep long multi-GPU runs from crashing mid-training:

  * get_rope_index patch — rebuilds mm_token_type_ids from input_ids so TRL's
    left-padded VLM generation can't desync vision tokens (the classic
    "shape mismatch [3, N] vs [3, M]" crash).
  * prompt-fits-budget — every prompt is guaranteed to fit max_prompt_length so
    truncation never cuts image tokens (the other source of rope mismatches).
  * DDP attribute forwarding — lets Unsloth's compute_loss read model.config etc.
    through DistributedDataParallel under multi-GPU.
  * forced generation length — Unsloth silently resets max_new_tokens to 256;
    we re-apply --max_completion_length after the trainer is built.

The get_rope_index patch reproduces the transformers >= 5.3 Qwen2.5-VL
``get_rope_index(input_ids, mm_token_type_ids, ...)`` API; older versions
(including 4.x) have a different signature that the patch does not handle.

Usage (from the repo root, with the package installed: pip install -e ".[train]"):
    python train/GRPO/train_grpo.py \
        --dataset_path data/grpo_subset.json \
        --sft_adapter_path checkpoints/<sft-run>/lora_adapter
"""

import argparse
import json
import logging
import os
import re
import shutil as _shutil
from argparse import ArgumentParser, Namespace
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Delete a stale unsloth_compiled_cache/ before importing Unsloth — cached kernels
# from a different model/shape can trigger runtime shape-mismatch bugs. Unsloth
# writes its cache to $UNSLOTH_COMPILE_LOCATION (default ./unsloth_compiled_cache,
# relative to the working directory). Multi-GPU safe: only local rank 0 deletes;
# other ranks wait so they don't race on the rmtree.
_compiled_cache = os.path.abspath(os.environ.get("UNSLOTH_COMPILE_LOCATION") or "unsloth_compiled_cache")
_local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
if _local_rank == 0:
    if os.path.isdir(_compiled_cache):
        _shutil.rmtree(_compiled_cache, ignore_errors=True)
        print("[startup] cleared stale unsloth_compiled_cache", flush=True)
else:
    import time as _time

    _deadline = _time.time() + 30.0
    while os.path.isdir(_compiled_cache) and _time.time() < _deadline:
        _time.sleep(0.2)

# Suppress AMD/ROCm detection signals so Unsloth takes the CUDA path on HPC nodes
# that carry residual ROCm artifacts (mirrors ../SFT/train.py).
_real_path_exists = os.path.exists
_real_shutil_which = _shutil.which
os.path.exists = lambda p: False if p == "/dev/kfd" else _real_path_exists(p)
_shutil.which = lambda cmd, *a, **kw: (None if cmd in ("rocminfo", "rocm-smi", "hipcc") else _real_shutil_which(cmd, *a, **kw))
_saved_amd_env = {k: os.environ.pop(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}

from unsloth import FastVisionModel  # noqa: E402

os.path.exists = _real_path_exists
_shutil.which = _real_shutil_which
os.environ.update(_saved_amd_env)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as _DDP  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from openmedreason.dataset.format import _remap_path, build_user_prompt  # noqa: E402
from rewards import correctness_reward_func, formatting_reward_func  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DDP attribute forwarding. DDP only proxies ``forward``; accessing
# ``ddp_model.config`` / ``.generation_config`` raises AttributeError, which
# breaks Unsloth's GRPO compute_loss. Fall back to reading from self.module.
# No-op on single GPU (DDP isn't used).
# ---------------------------------------------------------------------------
if not getattr(_DDP, "_omr_attr_forward_installed", False):
    _orig_ddp_getattr = _DDP.__getattr__

    def _ddp_getattr(self, name):
        try:
            return _orig_ddp_getattr(self, name)
        except AttributeError:
            module = self.__dict__.get("_modules", {}).get("module")
            if module is None:
                raise
            return getattr(module, name)

    _DDP.__getattr__ = _ddp_getattr
    _DDP._omr_attr_forward_installed = True


def _patch_qwen2_5_vl_get_rope_index() -> None:
    """Fix Qwen2.5-VL ``get_rope_index`` for TRL/Unsloth batched VLM generation.

    In TRL's GRPO generation path ``input_ids``/``attention_mask`` are left-padded
    per sequence, but the ``mm_token_type_ids`` handed to the model is padded
    inconsistently, so native ``get_rope_index`` drops image tokens and the vision
    position count disagrees with ``image_grid_thw`` — dying with::

        RuntimeError: shape mismatch: value tensor of shape [3, N]
        cannot be broadcast to indexing result of shape [3, M]

    ``input_ids`` are the source of truth (their ``<image_pad>`` ids align with
    ``attention_mask``), so we rebuild ``mm_token_type_ids`` from ``input_ids`` and
    then run the native algorithm verbatim. A correctness fix — no clamping.

    The replacement has the transformers 5.x (>= 5.3) signature
    ``get_rope_index(input_ids, mm_token_type_ids, image_grid_thw, ...)`` and calls
    ``self.get_vision_position_ids``; earlier versions (all of 4.x, and 5.0-5.2)
    have neither, so on those the patch is skipped and the native method is used.
    """
    import inspect
    import itertools

    try:
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as _m
    except Exception as exc:  # pragma: no cover - only if model not installed
        print(f"[startup] Qwen2.5-VL modeling not importable, skipping rope patch: {exc}", flush=True)
        return

    _target_cls = getattr(_m, "Qwen2_5_VLModel", None)
    if _target_cls is None or not hasattr(_target_cls, "get_rope_index"):
        print("[startup] WARNING: Qwen2_5_VLModel has no get_rope_index - skipping patch", flush=True)
        return
    if "mm_token_type_ids" not in inspect.signature(_target_cls.get_rope_index).parameters:
        print("[startup] transformers < 5.3: native get_rope_index kept, skipping rope patch", flush=True)
        return

    def _patched(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None,
                 second_per_grid_ts=None, attention_mask=None, **kwargs):
        # Rebuild mm_token_type_ids from input_ids so it is guaranteed aligned
        # with input_ids / attention_mask (the actual bug fix).
        img_id = getattr(self.config, "image_token_id", None)
        vid_id = getattr(self.config, "video_token_id", None)
        if img_id is not None and input_ids is not None:
            rebuilt = torch.zeros_like(input_ids)
            rebuilt[input_ids == img_id] = 1
            if vid_id is not None:
                rebuilt[input_ids == vid_id] = 2
            mm_token_type_ids = rebuilt

        # --- native Qwen2_5_VLModel.get_rope_index algorithm (verbatim) ---
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        tokens_per_second = self.config.vision_config.tokens_per_second

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3, input_ids.shape[0], input_ids.shape[1], dtype=input_ids.dtype, device=input_ids.device
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        second_per_grid_ts = iter(second_per_grid_ts) if second_per_grid_ts is not None else iter([1] * input_ids.shape[1])

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                input_type_group.append((key, group[0][0], group[-1][0] + 1))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:
                    grid_thw = next(grid_iters[modality_type])
                    time_interval = tokens_per_second * int(next(second_per_grid_ts)) if modality_type == 2 else 1
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, time_interval, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    _target_cls.get_rope_index = _patched
    print("[startup] patched Qwen2_5_VLModel.get_rope_index (rebuild mm_token_type_ids from input_ids)", flush=True)


_patch_qwen2_5_vl_get_rope_index()

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Longest image side (pixels) fed to the policy; the image processor's max_pixels
# is set to its square. Images are shrunk further if a prompt would not fit
# --max_prompt_length (see _fit_samples_to_budget).
VISION_MAX_SIDE_PX = 384
# Set at runtime from image_processor (patch_size * merge_size). Keeping both
# image dims a multiple of this makes the processor's <|image_pad|> count match
# the vision position count in get_rope_index.
_RESIZE_FACTOR = 32


def _extract_image_path(sample: dict) -> str:
    raw = sample.get("image")
    if isinstance(raw, str) and raw.strip():
        return _remap_path(raw.strip())
    return ""


def _extract_gold_answer(gpt_turn: dict) -> str:
    """Pull the ground-truth answer out of the SFT gpt turn."""
    text = gpt_turn.get("value", "")
    answer_m = _ANSWER_RE.search(text)
    if answer_m:
        return answer_m.group(1).strip()
    think_m = _THINK_RE.search(text)
    if think_m:
        return text[think_m.end():].strip()
    return text.strip()


def _resize_for_qwen_vl(img: Image.Image, max_px: int, factor: int) -> Image.Image:
    """Resize so the longest side <= max_px and both dims are multiples of ``factor``."""
    w, h = img.size
    scale = min(max_px / max(w, h), 1.0)
    new_w = max(factor, round(w * scale / factor) * factor)
    new_h = max(factor, round(h * scale / factor) * factor)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img


class GRPOVisionDataset(torch.utils.data.Dataset):
    """Lazy-loading dataset for GRPOTrainer — images are opened on access."""

    def __init__(self, records: list[dict], resize_factor: int = _RESIZE_FACTOR) -> None:
        self.records = records
        self.resize_factor = resize_factor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        image = Image.open(rec["image_path"]).convert("RGB")
        image = _resize_for_qwen_vl(image, int(rec.get("max_px", VISION_MAX_SIDE_PX)), self.resize_factor)
        return {
            "prompt": rec["prompt"],
            "image": image,
            "answer": rec["answer"],
            "source": rec.get("source", ""),
            "sample_id": rec.get("sample_id", ""),
        }


def _is_excluded_source(source: str | None, exclude_sources: frozenset[str]) -> bool:
    src = (source or "").strip()
    if not src:
        return False
    return src in exclude_sources or "test" in src.lower()


def load_grpo_dataset(dataset_path: str, exclude_sources: frozenset[str] = frozenset()) -> GRPOVisionDataset:
    """Load the GRPO subset (SFT conversations+image JSON) for GRPOTrainer.

    Builds a single user turn (image + cleaned question + answer-format suffix)
    as the prompt, and extracts the gold answer from the gpt turn. Rows whose
    ``source`` is excluded (or contains ``test``), or with a missing image or
    empty answer, are dropped.
    """
    if Path(dataset_path).suffix.lower() == ".jsonl":
        with open(dataset_path, encoding="utf-8") as f:
            data = [json.loads(line) for line in f if line.strip()]
    else:
        with open(dataset_path, encoding="utf-8") as f:
            data = json.load(f)

    records = []
    skipped = 0
    for sample in data:
        if _is_excluded_source(sample.get("source"), exclude_sources):
            skipped += 1
            continue

        image_path = _extract_image_path(sample)
        if not image_path or not os.path.exists(image_path):
            skipped += 1
            continue

        convs = sample.get("conversations", [])
        human_turn = next((c for c in convs if c["from"] == "human"), None)
        gpt_turn = next((c for c in convs if c["from"] == "gpt"), None)
        if human_turn is None or gpt_turn is None:
            skipped += 1
            continue

        answer = _extract_gold_answer(gpt_turn)
        if not answer:
            skipped += 1
            continue

        # Same prompt as SFT and evaluation (vision markers stripped + answer-format instruction).
        question = build_user_prompt(human_turn["value"])
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        records.append(
            {
                "prompt": prompt,
                "image_path": image_path,
                "answer": answer,
                "source": (sample.get("source") or "").strip(),
                "sample_id": (sample.get("id") or "").strip(),
            }
        )

    if skipped:
        logger.warning("Skipped %d samples (excluded source / missing image / no answer)", skipped)
    logger.info("Loaded %d GRPO samples from %s", len(records), dataset_path)
    return GRPOVisionDataset(records)


def _fit_samples_to_budget(records: list[dict], processor, max_prompt_length: int, factor: int,
                           margin: int = 32) -> tuple[list[dict], int, int]:
    """Guarantee every prompt fits in ``max_prompt_length - margin`` tokens.

    Shrinks images in ``factor`` steps until the text + image-pad tokens fit, so
    prompt truncation never cuts image tokens (which would desync processor pad
    counts from model position IDs). Returns (kept, dropped, shrunk).
    """
    patch_size = int(getattr(processor.image_processor, "patch_size", 16))
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))
    merge_length = merge_size**2
    budget = max_prompt_length - margin
    vision_wrapper = 3  # vision_start + vision_end + placeholder

    def _text_only(prompt: list[dict]) -> list[dict]:
        out: list[dict] = []
        for msg in prompt:
            content = msg.get("content")
            if isinstance(content, list):
                out.append({"role": msg["role"], "content": [x for x in content if x.get("type") != "image"]})
            else:
                out.append(msg)
        return out

    def _count_text_tokens(prompt: list[dict]) -> int | None:
        try:
            result = processor.apply_chat_template(_text_only(prompt), add_generation_prompt=True, tokenize=True)
        except Exception:
            return None
        if isinstance(result, dict):
            result = result.get("input_ids")
        if result is None:
            return None
        if hasattr(result, "shape"):
            return int(result.shape[-1])
        if isinstance(result, list):
            return len(result[0]) if result and isinstance(result[0], list) else len(result)
        return None

    kept: list[dict] = []
    dropped = 0
    shrunk = 0
    for rec in records:
        text_tokens = _count_text_tokens(rec["prompt"])
        if text_tokens is None:
            dropped += 1
            continue
        try:
            with Image.open(rec["image_path"]) as im:
                w0, h0 = im.size
        except Exception:
            dropped += 1
            continue

        max_px = VISION_MAX_SIDE_PX
        fits = False
        while max_px >= 2 * factor:
            scale = min(max_px / max(w0, h0), 1.0)
            w = max(factor, round(w0 * scale / factor) * factor)
            h = max(factor, round(h0 * scale / factor) * factor)
            pads = (w // patch_size) * (h // patch_size) // merge_length
            if text_tokens + pads + vision_wrapper <= budget:
                rec["max_px"] = max_px
                kept.append(rec)
                shrunk += int(max_px < VISION_MAX_SIDE_PX)
                fits = True
                break
            max_px -= factor
        if not fits:
            dropped += 1

    return kept, dropped, shrunk


def main(args: Namespace) -> None:
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("medium")

    exclude_sources = frozenset(s.strip() for s in (args.exclude_sources or []) if s and s.strip())

    print(f"Loading GRPO subset from: {args.dataset_path}")
    train_dataset = load_grpo_dataset(args.dataset_path, exclude_sources=exclude_sources)
    print(f"Dataset size: {len(train_dataset)} samples")

    # Resume from the SFT-exported LoRA adapter — GRPO continues to train exactly
    # the modules SFT targeted (LM attention + MLP; vision frozen).
    print(f"Loading SFT-finetuned model from: {args.sft_adapter_path}")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.sft_adapter_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        dtype=torch.bfloat16,
    )

    # Harmonise the image_processor with our pre-resize so pad counts and vision
    # positions agree, then guarantee every prompt fits the token budget.
    if hasattr(tokenizer, "image_processor"):
        ip = tokenizer.image_processor
        patch_size = int(getattr(ip, "patch_size", 16))
        merge_size = int(getattr(ip, "merge_size", 2))
        factor = patch_size * merge_size
        train_dataset.resize_factor = factor

        ip.size = {"shortest_edge": factor * factor, "longest_edge": VISION_MAX_SIDE_PX**2}
        # min/max_pixels are writable on some processor versions and read-only
        # (derived from `size`) on others — assign only where a setter exists.
        for _attr, _val in (("min_pixels", factor * factor), ("max_pixels", VISION_MAX_SIDE_PX**2)):
            try:
                setattr(ip, _attr, _val)
            except AttributeError:
                pass

        kept, dropped, shrunk = _fit_samples_to_budget(train_dataset.records, tokenizer, args.max_prompt_length, factor)
        train_dataset.records = kept
        print(f"[prompt-fit] kept={len(kept)} dropped={dropped} shrunk={shrunk} (budget={args.max_prompt_length - 32})")
        if not kept:
            raise RuntimeError(
                "No samples fit inside max_prompt_length even at the smallest image size; raise --max_prompt_length."
            )

    report_to = "wandb" if args.wandb_project else "none"
    if report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_entity:
            os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)

    grpo_kwargs = dict(
        output_dir=args.output_dir,
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        max_grad_norm=args.max_grad_norm,  # default 0.1 (tight clip)
        logging_steps=args.log_every_n_steps,
        log_completions=True,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.max_epochs,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        report_to=report_to,
        seed=args.seed,
        bf16=True,
        loss_type=args.loss_type,
        importance_sampling_level=args.importance_sampling_level,  # 'token' = GRPO, 'sequence' = GSPO
        epsilon=args.epsilon,
        beta=args.beta,  # KL coefficient vs the reference policy; 0.0 = no KL term
        mask_truncated_completions=False,
        # Only affects chat templates that read `enable_thinking` (e.g. Qwen3);
        # the Qwen2.5-VL template ignores it.
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
    )
    if args.epsilon_high is not None:
        grpo_kwargs["epsilon_high"] = args.epsilon_high
    if args.save_total_limit is not None:
        grpo_kwargs["save_total_limit"] = args.save_total_limit

    # Different TRL versions accept different subsets of these knobs (e.g. TRL
    # dropped max_prompt_length from GRPOConfig; older ones lack epsilon_high /
    # importance_sampling_level / chat_template_kwargs). Keep every *supported*
    # field and drop only genuinely-unsupported ones — never silently pop `beta`.
    import dataclasses as _dc

    valid_fields = {f.name for f in _dc.fields(GRPOConfig)}
    unsupported = {k: grpo_kwargs.pop(k) for k in list(grpo_kwargs) if k not in valid_fields}
    if unsupported:
        print(f"[grpo-config] this TRL's GRPOConfig doesn't accept {sorted(unsupported)} — dropping.", flush=True)
    training_args = GRPOConfig(**grpo_kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        reward_funcs=[formatting_reward_func, correctness_reward_func],
        train_dataset=train_dataset,
    )

    # Unsloth rebuilds generation_config in GRPOTrainer.__init__ and silently
    # defaults max_new_tokens to 256 — force it back to our completion length.
    if hasattr(trainer, "generation_config"):
        trainer.generation_config.max_new_tokens = args.max_completion_length
        print(f"[trainer] generation_config.max_new_tokens forced to {args.max_completion_length}", flush=True)

    print("Starting GRPO training...")
    trainer.train()

    out = os.path.join(args.output_dir, "grpo_lora")
    print(f"Saving LoRA adapters to: {out}")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    if args.save_merged_16bit:
        merged_dir = os.path.join(args.output_dir, "grpo_merged_16bit")
        print(f"Saving merged 16-bit model to: {merged_dir}")
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    print("GRPO training complete!")


if __name__ == "__main__":
    parser = ArgumentParser(description="GRPO fine-tuning for medical VQA")

    # Data
    parser.add_argument("--dataset_path", type=str, default="data/grpo_subset.json",
                        help="GRPO subset in the SFT conversations+image format: a JSON array, or JSONL "
                        "(one record per line) if the suffix is .jsonl.")
    parser.add_argument("--exclude_sources", type=str, nargs="+", default=None,
                        help="Drop rows whose 'source' equals any of these (rows whose 'source' contains "
                        "'test', any case, are always dropped).")

    # Model / checkpoint — GRPO always resumes from the exported SFT LoRA adapter
    # and refines exactly the modules SFT trained (LM attention + MLP; vision frozen).
    parser.add_argument("--sft_adapter_path", type=str, required=True,
                        help="Exported SFT LoRA adapter (from ../SFT/export_sft_checkpoint.py); records its base model.")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)

    # GRPO hyperparameters — conservative defaults tuned for stability. Several
    # differ from the paper's reported run (Appendix B.2); see README.md.
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Small LR; GRPO diverges above ~1e-5.")
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=0.1, help="Tight gradient clip — main explosion guard.")
    parser.add_argument("--batch_size", type=int, default=1, help="per_device_train_batch_size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_generations", type=int, default=4,
                        help="Rollouts per prompt (GRPO group size). Raise to 8 if memory allows.")
    parser.add_argument("--max_prompt_length", type=int, default=1024,
                        help="Prompt token budget: images are shrunk so every prompt fits (budget - 32); also passed "
                        "to GRPOConfig on TRL versions that still accept it.")
    parser.add_argument("--max_completion_length", type=int, default=1024)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=-1, help="Max steps (-1 = use max_epochs).")
    parser.add_argument("--loss_type", type=str, default="dr_grpo", choices=["grpo", "dr_grpo", "bnpo", "dapo"],
                        help="Loss aggregation. 'dr_grpo' removes GRPO's length bias.")
    parser.add_argument("--importance_sampling_level", type=str, default="sequence", choices=["token", "sequence"],
                        help="'token' = standard GRPO per-token ratios; 'sequence' = GSPO (one length-normalized "
                        "ratio per sequence).")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Clip range for the importance ratio.")
    parser.add_argument("--epsilon_high", type=float, default=None, help="Asymmetric upper clip; defaults to --epsilon.")
    parser.add_argument("--beta", type=float, default=0.0,
                        help="KL coefficient vs the SFT reference. 0.0 = no ref pass; 0.01-0.04 anchors the policy.")
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="Passed to the chat template as enable_thinking. Qwen2.5-VL's template ignores it, so it "
                        "has no effect there; the prompt always asks for <think>...</think> then <answer>...</answer>.")

    # Logging & saving
    parser.add_argument("--output_dir", type=str, default="./checkpoints/grpo")
    parser.add_argument("--run_name", type=str, default="openmedreason-grpo")
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=None, help="Max checkpoints to keep (None = all).")
    parser.add_argument("--log_every_n_steps", type=int, default=1)
    parser.add_argument("--save_merged_16bit", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)

    main(parser.parse_args())
