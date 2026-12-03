# isort: skip_file  — unsloth MUST be imported after the AMD-suppression setup
# below; do not let isort reorder imports in this file.
import os
from argparse import ArgumentParser, Namespace

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Unsloth MUST be imported before torch / transformers so its optimisations
# are applied and it can correctly detect the accelerator.
# On HPC clusters with NVIDIA GPUs but residual AMD/ROCm artefacts (/dev/kfd,
# rocminfo, rocm-smi), unsloth's device probe false-positives as AMD when
# NVML init is slow on a node.  Suppress every AMD-detection signal during
# the import so unsloth falls through to the real CUDA path.
import shutil as _shutil

_real_path_exists = os.path.exists
_real_shutil_which = _shutil.which

os.path.exists = lambda p: False if p == "/dev/kfd" else _real_path_exists(p)
_shutil.which = lambda cmd, *a, **kw: (
    None if cmd in ("rocminfo", "rocm-smi", "hipcc")
    else _real_shutil_which(cmd, *a, **kw)
)
_saved_amd_env = {k: os.environ.pop(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if k in os.environ}

import unsloth  # noqa: F401  — side-effects only
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator

os.path.exists = _real_path_exists
_shutil.which = _real_shutil_which
os.environ.update(_saved_amd_env)

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, RichModelSummary
import wandb
import wandb.util as _wandb_util

# Some HPC Python wheelhouses ship placeholder stub packages whose
# importlib.metadata entry has d.metadata == None.  Older wandb versions'
# working_set() read d.metadata["Name"] unconditionally and crash on them
# (recent wandb releases already skip such entries).  Replace the generator
# with one that skips any distribution that has no parseable metadata.
def _safe_working_set():
    import importlib.metadata as _imeta
    _IsDist = _wandb_util.InstalledDistribution
    for d in _imeta.distributions():
        try:
            name = d.metadata["Name"]
            if name is not None:
                yield _IsDist(key=name, version=d.version)
        except Exception:
            pass

_wandb_util.working_set = _safe_working_set

from pytorch_lightning.loggers import WandbLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset
from transformers import logging

from openmedreason.dataset import (
    SFT_INCLUDE_SOURCES,
    load_vision_dataset,
)
from openmedreason.utils import str2bool

logging.set_verbosity_error()


def _empty_iterable_dataloader() -> DataLoader:
    """Lightning requires val_dataloader() to be iterable; return 0 batches when there is no val set."""
    return DataLoader(
        TensorDataset(torch.empty(0, dtype=torch.long)),
        batch_size=1,
        num_workers=0,
        pin_memory=False,
    )


class Qwen2_5_VLSFTModule(pl.LightningModule):
    """
    LoRA SFT of a Qwen2.5-VL model (Unsloth FastVisionModel) with PyTorch Lightning.
    """

    def __init__(
        self,
        args: Namespace,
        train_dataset: list[dict],
        val_dataset: list[dict] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(args)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # Load model and tokenizer with Unsloth
        self.model, self.tokenizer = FastVisionModel.from_pretrained(
            model_name=self.hparams.model_name,
            max_seq_length=self.hparams.max_seq_length,
            use_gradient_checkpointing=self.hparams.use_gradient_checkpointing,
            load_in_4bit=False,
            dtype=torch.bfloat16,
        )

        # Apply LoRA adapters. When --finetune_embeddings is True, additionally
        # full-finetune embed_tokens + lm_head (PEFT modules_to_save: trainable
        # full-rank copies, no LoRA). For Qwen2.5-VL-7B these two matrices are
        # ~0.55B parameters each, so this adds substantial memory for weights,
        # gradients and optimizer state.
        peft_kwargs = dict(
            finetune_vision_layers=self.hparams.finetune_vision_layers,
            finetune_language_layers=self.hparams.finetune_language_layers,
            finetune_attention_modules=self.hparams.finetune_attention_modules,
            finetune_mlp_modules=self.hparams.finetune_mlp_modules,
            r=self.hparams.lora_r,
            lora_alpha=self.hparams.lora_alpha,
            lora_dropout=self.hparams.lora_dropout,
            bias="none",
            random_state=self.hparams.seed,
            use_rslora=self.hparams.use_rslora,
            loftq_config=None,
        )
        if getattr(self.hparams, "finetune_embeddings", False):
            peft_kwargs["modules_to_save"] = ["embed_tokens", "lm_head"]

        self.model = FastVisionModel.get_peft_model(self.model, **peft_kwargs)

        # Explicitly freeze the vision-language projector (model.visual.merger)
        # when --finetune_projector False. The merger is already outside the LoRA
        # regex when finetune_vision_layers=False, but this makes the freeze
        # explicit and auditable regardless of how vision layers are configured.
        if not getattr(self.hparams, "finetune_projector", True):
            frozen = 0
            for name, param in self.model.named_parameters():
                if "merger" in name:
                    param.requires_grad_(False)
                    frozen += 1
            if frozen:
                print(f"[train.py] Froze {frozen} projector (merger) parameters.")

        # Enable training mode
        FastVisionModel.for_training(self.model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Forward pass.
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        outputs = self.forward(**batch)
        loss = outputs.loss

        self.log(
            "train_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=self.hparams.batch_size,
        )
        self.log(
            "lr",
            self.lr_schedulers().get_last_lr()[0],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=self.hparams.batch_size,
        )
        self.log("step", self.global_step, on_step=True, batch_size=self.hparams.batch_size)

        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        outputs = self.forward(**batch)
        loss = outputs.loss
        self.log(
            "val_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=self.hparams.batch_size,
        )
        return loss

    def configure_optimizers(self) -> dict:
        """
        Configure the optimizers and learning rate schedulers.
        """
        vision_lr = self.hparams.vision_learning_rate
        trainable_params = [(n, p) for n, p in self.named_parameters() if p.requires_grad]

        if vision_lr is not None:
            def _is_vision_param(param_name: str) -> bool:
                name = param_name.lower()
                return any(token in name for token in ("vision", "visual", "image", "img"))

            vision_params = [p for n, p in trainable_params if _is_vision_param(n)]
            other_params = [p for n, p in trainable_params if not _is_vision_param(n)]
            param_groups = []
            if other_params:
                param_groups.append({"params": other_params, "lr": self.hparams.learning_rate})
            if vision_params:
                param_groups.append({"params": vision_params, "lr": vision_lr})
            if not param_groups:
                raise RuntimeError("No trainable parameters found for optimizer setup.")
            optimizer = AdamW(
                param_groups,
                weight_decay=self.hparams.weight_decay,
            )
        else:
            optimizer = AdamW(
                self.parameters(),
                lr=self.hparams.learning_rate,
                weight_decay=self.hparams.weight_decay,
            )

        total_steps = self.trainer.estimated_stepping_batches
        warmup_steps = int(self.hparams.warmup_ratio * total_steps)
        decay_steps = total_steps - warmup_steps

        warmup = LinearLR(
            optimizer,
            start_factor=1e-8,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        decay = CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,
            eta_min=self.hparams.learning_rate * 0.1,
        )
        scheduler = SequentialLR(
            optimizer=optimizer,
            schedulers=[warmup, decay],
            milestones=[warmup_steps],
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def _build_dataloader(self, dataset: list[dict], shuffle: bool) -> DataLoader:
        # Mask the user/system prompt so loss is only computed on the assistant
        # turn (the <think>...</think> reasoning + final answer, as built by
        # format_as_conversation). The markers below match the Qwen2.5-VL
        # (ChatML) chat template turn delimiters.
        collate_fn = UnslothVisionDataCollator(
            self.model,
            self.tokenizer,
            train_on_responses_only=True,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        return DataLoader(
            dataset=dataset,
            shuffle=shuffle,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=self.hparams.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._build_dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            return _empty_iterable_dataloader()
        return self._build_dataloader(self.val_dataset, shuffle=False)


def main(args: Namespace) -> None:
    """
    Main training function.
    """
    pl.seed_everything(args.seed)
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("medium")

    if not str(args.dataset_path).strip():
        raise ValueError(
            "dataset_path is empty. If you use sh_train.sh, ensure DATASET_PATH is set "
            "(the script passes --dataset_path \"$DATASET_PATH\")."
        )

    # Load training dataset.
    # SFT_INCLUDE_SOURCES is the sole source filter: only samples whose
    # ``source`` is in that allowlist are kept. Edit the set in
    # openmedreason/dataset/load.py to change the training mix; set
    # include_sources=None here to train on every source in the dataset file.
    # (The validation set below is not source-filtered.)
    train_dataset = load_vision_dataset(
        dataset_path=args.dataset_path,
        enable_reasoning=args.enable_reasoning,
        include_sources=SFT_INCLUDE_SOURCES,
    )
    val_dataset = None
    if args.val_dataset_path:
        val_dataset = load_vision_dataset(
            dataset_path=args.val_dataset_path,
            enable_reasoning=args.enable_reasoning,
        )

    # Initialize logger
    logger = WandbLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.run_name,
        resume="allow" if args.previous_checkpoint else None,
        log_model=False,
    )

    # Initialize callbacks
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    # train_loss_epoch is only present after an epoch ends; ModelCheckpoint skips
    # every_n_train_steps saves until the monitor exists (PL defers to validation).
    # With no val set, that never happens — use step-level train_loss instead.
    monitor_metric = "val_loss" if val_dataset is not None else "train_loss"
    callbacks = [
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename=f"{args.run_name}-{{epoch:02d}}-{{step:04d}}",
            monitor=monitor_metric,
            mode="min",
            save_top_k=args.save_top_k,
            save_last=True,
            every_n_train_steps=args.save_every_n_steps or None,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
        RichModelSummary(max_depth=2),
    ]

    # Initialize model
    model = Qwen2_5_VLSFTModule(
        args=args,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )

    # Initialize trainer
    trainer_kw: dict = dict(
        logger=logger,
        callbacks=callbacks,
        max_epochs=args.max_epochs,
        devices=args.devices,
        accelerator="gpu",
        precision="bf16-mixed",
        num_nodes=args.num_nodes,
        strategy=args.strategy,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.gradient_accumulation_steps,
        log_every_n_steps=args.log_every_n_steps,
        enable_model_summary=True,
        enable_progress_bar=True,
    )
    if val_dataset is None:
        trainer_kw["limit_val_batches"] = 0
        trainer_kw["num_sanity_val_steps"] = 0
    trainer = pl.Trainer(**trainer_kw)

    # Train the model
    trainer.fit(model, ckpt_path=args.previous_checkpoint)


if __name__ == "__main__":
    parser = ArgumentParser()

    # Training arguments
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--strategy", type=str, default="auto")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_clip_val", type=float, default=1.0)
    parser.add_argument("--log_every_n_steps", type=int, default=1)

    # Wandb arguments
    parser.add_argument("--wandb_project", type=str, default="openmedreason")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--run_name", type=str, default="test-run")

    # Checkpoint arguments
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    parser.add_argument("--save_top_k", type=int, default=1)
    parser.add_argument("--save_every_n_steps", type=int, default=500,
                        help="Save a checkpoint every N optimizer steps (0 = save once per epoch).")
    parser.add_argument("--previous_checkpoint", type=str, default=None)

    # Dataset arguments
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to the materialized training dataset: a .json array or .jsonl file "
                             "(see build_dataset.py)")
    parser.add_argument("--val_dataset_path", type=str, default=None,
                        help="Optional validation dataset (.json or .jsonl, same format)")
    parser.add_argument("--enable_reasoning", type=str2bool, default=True,
                        help="Include <think>reasoning</think> in assistant turns")

    # Model arguments
    parser.add_argument("--model_name", type=str, default="unsloth/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--use_gradient_checkpointing", type=lambda v: v if v == "unsloth" else str2bool(v),
                        default="unsloth", help="'unsloth' (default), True or False.")

    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--use_rslora", type=str2bool, default=False)
    parser.add_argument("--finetune_vision_layers", type=str2bool, default=True)
    parser.add_argument("--finetune_language_layers", type=str2bool, default=True)
    parser.add_argument("--finetune_attention_modules", type=str2bool, default=True)
    parser.add_argument("--finetune_mlp_modules", type=str2bool, default=True)
    parser.add_argument("--finetune_projector", type=str2bool, default=True,
                        help="If False, freeze the vision-language projector (model.visual.merger) "
                             "even when vision layers are otherwise trainable.")
    parser.add_argument("--finetune_embeddings", type=str2bool, default=False,
                        help="If True, full-finetune embed_tokens + lm_head "
                             "(modules_to_save) in addition to LoRA. Adds ~1.1B "
                             "trainable parameters for Qwen2.5-VL-7B (plus their "
                             "gradients and optimizer state).")

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument(
        "--vision_learning_rate",
        type=float,
        default=None,
        help="Optional separate LR for vision/image parameters; defaults to --learning_rate when unset.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()
    main(args)
