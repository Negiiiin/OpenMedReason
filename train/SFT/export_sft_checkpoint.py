# isort: skip_file  — unsloth MUST be imported after the AMD-suppression setup
# below; do not let isort reorder imports in this file.
"""Export a Lightning SFT checkpoint to Hugging Face LoRA adapter format.

The SFT training (train.py) saves full Lightning .ckpt files that bundle
optimizer state, scheduler state, and the Unsloth/PEFT model weights.
This script extracts the LoRA adapter and saves it in HuggingFace format
so it can be loaded by GRPOTrainer / FastVisionModel for GRPO fine-tuning.

The LoRA config here must match the one used for training. The defaults are
the sh_train.sh configuration (r=128, alpha=256, LoRA on the language attention
+ MLP modules, vision frozen, no rsLoRA, no embedding fine-tuning); pass the
matching flags (--lora_r, --lora_alpha, --use_rslora, --finetune_* True/False)
for any other training config.

Usage (for a checkpoint trained with sh_train.sh):
    python train/SFT/export_sft_checkpoint.py \
        --lightning_ckpt /path/to/checkpoint.ckpt \
        --output_dir /path/to/exported_lora \
        --model_name unsloth/Qwen2.5-VL-7B-Instruct
"""

import os
from argparse import ArgumentParser

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import shutil as _shutil

_real_path_exists = os.path.exists
_real_shutil_which = _shutil.which
os.path.exists = lambda p: False if p == "/dev/kfd" else _real_path_exists(p)
_shutil.which = lambda cmd, *a, **kw: (
    None if cmd in ("rocminfo", "rocm-smi", "hipcc")
    else _real_shutil_which(cmd, *a, **kw)
)
_saved_amd_env = {k: os.environ.pop(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}

import unsloth  # noqa: F401
from unsloth import FastVisionModel

os.path.exists = _real_path_exists
_shutil.which = _real_shutil_which
os.environ.update(_saved_amd_env)

import torch

from openmedreason.utils import str2bool


def main():
    parser = ArgumentParser(description="Export Lightning SFT checkpoint to HF LoRA adapters")
    parser.add_argument("--lightning_ckpt", type=str, required=True,
                        help="Path to the Lightning .ckpt file from SFT training")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the exported LoRA adapters + tokenizer")
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_seq_length", type=int, default=4096)

    parser.add_argument("--lora_r", type=int, default=128)
    parser.add_argument("--lora_alpha", type=int, default=256)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--use_rslora", type=str2bool, default=False)
    parser.add_argument("--finetune_vision_layers", type=str2bool, default=False)
    parser.add_argument("--finetune_language_layers", type=str2bool, default=True)
    parser.add_argument("--finetune_attention_modules", type=str2bool, default=True)
    parser.add_argument("--finetune_mlp_modules", type=str2bool, default=True)
    parser.add_argument("--finetune_embeddings", type=str2bool, default=False,
                        help="Set True if training used --finetune_embeddings True (embed_tokens + lm_head).")

    args = parser.parse_args()

    print(f"Loading base model: {args.model_name}")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=False,
        dtype=torch.bfloat16,
    )

    print("Applying LoRA adapters (same config as SFT)...")
    peft_kwargs = {
        "finetune_vision_layers": args.finetune_vision_layers,
        "finetune_language_layers": args.finetune_language_layers,
        "finetune_attention_modules": args.finetune_attention_modules,
        "finetune_mlp_modules": args.finetune_mlp_modules,
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "random_state": 23,
        "use_rslora": args.use_rslora,
        "loftq_config": None,
    }
    if args.finetune_embeddings:
        peft_kwargs["modules_to_save"] = ["embed_tokens", "lm_head"]
    model = FastVisionModel.get_peft_model(model, **peft_kwargs)

    print(f"Loading Lightning checkpoint: {args.lightning_ckpt}")
    ckpt = torch.load(args.lightning_ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]

    # Lightning wraps the model under the LightningModule, so keys are prefixed
    # with "model." — strip that prefix for the PEFT model.
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k.removeprefix("model.")
        cleaned[new_key] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    # The checkpoint holds the LightningModule's full state dict (frozen base
    # weights + LoRA), so base weights are reloaded with identical values. A
    # LoRA key missing from the checkpoint means the LoRA config passed here
    # does not match the one used for training.
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing:
        print(f"WARNING: {len(lora_missing)} LoRA keys missing from checkpoint: {lora_missing[:5]}...")
    # Adapter weights the rebuilt model has no slot for are silently dropped.
    adapter_unexpected = [k for k in unexpected if "lora_" in k or "modules_to_save" in k]
    if adapter_unexpected:
        print(
            f"WARNING: {len(adapter_unexpected)} adapter keys in the checkpoint were not loaded "
            f"(LoRA config mismatch?): {adapter_unexpected[:5]}..."
        )
    print(f"Loaded state dict: {len(cleaned)} keys, {len(missing)} missing, {len(unexpected)} unexpected")

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Saving LoRA adapters to: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done! Pass this directory as --sft_adapter_path to train/GRPO/train_grpo.py")


if __name__ == "__main__":
    main()
