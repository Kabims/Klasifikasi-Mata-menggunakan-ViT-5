"""Training and validation engine for ViT-5 on ODIR-5K."""

import csv
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from eyevit5.constants import LABELS
from eyevit5.eval.metrics import compute_all_metrics

logger = logging.getLogger(__name__)


def build_optimizer(
    model: nn.Module,
    lr: float = 5.0e-5,
    weight_decay: float = 0.003,
) -> AdamW:
    """Build AdamW optimizer with selective weight decay filtering.

    Weight decay is EXCLUDED from:
    - 1D parameters (biases, normalization weights)
    - pos_embed, cls_token, reg_token
    - LayerScale parameters (gamma_1, gamma_2)
    """
    no_decay_names = set()
    if hasattr(model, "no_weight_decay"):
        no_decay_names = set(model.no_weight_decay())

    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Exclude 1D tensors (bias, norm) or special tokens/LayerScale
        if (
            param.ndim <= 1
            or name in no_decay_names
            or any(k in name for k in ("bias", "norm", "pos_embed", "cls_token", "reg_token", "gamma_"))
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    logger.info(
        "Optimizer setup: %d decay params, %d no-decay params",
        len(decay_params),
        len(no_decay_params),
    )
    return AdamW(optim_groups, lr=lr)


def build_scheduler(
    optimizer: AdamW,
    max_epochs: int,
    min_lr: float = 1e-6,
) -> CosineAnnealingLR:
    """Build CosineAnnealingLR scheduler."""
    return CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=min_lr)


def _forward_batch(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Move monocular batch tensor to device and run forward pass."""
    return model(images.to(device, non_blocking=True))


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    max_grad_norm: float = 1.0,
    use_amp: bool = True,
) -> float:
    """Train for one epoch and return average loss."""
    model.train()
    running_loss = 0.0
    n_batches = len(dataloader)

    # Determine amp dtype
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for images, targets in tqdm(dataloader, desc="Training", leave=False):
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = _forward_batch(model, images, device)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = _forward_batch(model, images, device)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        running_loss += loss.item()

    return running_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    return_logits: bool = False,
):
    """Evaluate model on validation/test dataloader.

    Returns
    -------
    avg_loss, metrics_dict, y_true_all, y_prob_all (plus y_logits_all if return_logits=True)
    """
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_probs = []
    all_logits = []

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        images = batch[0]
        targets = batch[1].to(device, non_blocking=True)

        logits = _forward_batch(model, images, device)
        loss = criterion(logits, targets)
        running_loss += loss.item()

        if return_logits:
            all_logits.append(logits.cpu().numpy())
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.cpu().numpy())

    avg_loss = running_loss / max(len(dataloader), 1)
    y_true_all = np.vstack(all_targets)
    y_prob_all = np.vstack(all_probs)

    metrics = compute_all_metrics(y_true_all, y_prob_all, thresholds=0.5)
    if return_logits:
        y_logits_all = np.vstack(all_logits)
        return avg_loss, metrics, y_true_all, y_prob_all, y_logits_all
    return avg_loss, metrics, y_true_all, y_prob_all


def set_backbone_trainable(model: nn.Module, trainable: bool) -> int:
    """Freeze or unfreeze model.backbone parameters and return total trainable parameter count."""
    if hasattr(model, "backbone"):
        for param in model.backbone.parameters():
            param.requires_grad = trainable
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    device: torch.device,
    min_epochs: int = 10,
    max_epochs: int = 50,
    patience: int = 5,
    monitor: str = "val_macro_f1",
    save_dir: str | Path = "checkpoints",
    log_csv_path: Optional[str | Path] = None,
    use_amp: bool = True,
    freeze_epochs: int = 0,
    lr: float = 5.0e-5,
    lr_head_frozen: float = 3.0e-4,
    weight_decay: float = 0.003,
    model_name: str = "vit5_small",
    config: Optional[dict] = None,
) -> dict:
    """Full training pipeline with early stopping based on monitor metric (default: val_macro_f1)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_dir / "best.pt"

    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    monitor_low = monitor.lower()
    if "micro_f1" in monitor_low:
        metric_name = "Val Micro F1"
    elif "auc" in monitor_low:
        metric_name = "Val Macro AUC"
    else:
        metric_name = "Val Macro F1"
    best_score = -1.0
    best_epoch = -1
    epochs_no_improve = 0

    history = []
    csv_file = None
    csv_writer = None

    if log_csv_path is not None:
        log_csv_path = Path(log_csv_path)
        log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(log_csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "val_macro_f1",
            "val_micro_f1",
            "val_macro_auc",
            "val_macro_kappa",
            "learning_rate",
        ])

    logger.info("Starting training for up to %d epochs (min %d, patience %d, monitor: %s, freeze_epochs: %d)...", max_epochs, min_epochs, patience, metric_name, freeze_epochs)

    if freeze_epochs > 0:
        n_trainable = set_backbone_trainable(model, False)
        logger.info("[Stage 1: Freeze Backbone] Training classification head only for %d epochs (%d trainable params, lr=%.2e)", freeze_epochs, n_trainable, lr_head_frozen)
        optimizer = build_optimizer(model, lr=lr_head_frozen, weight_decay=weight_decay)
        scheduler = build_scheduler(optimizer, max_epochs=freeze_epochs, min_lr=lr)

    for epoch in range(1, max_epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            n_trainable = set_backbone_trainable(model, True)
            remaining_epochs = max(max_epochs - freeze_epochs, 1)
            logger.info("[Stage 2: Unfreeze Backbone] Unfreezing full model at epoch %d (%d trainable params, lr=%.2e)", epoch, n_trainable, lr)
            optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
            scheduler = build_scheduler(optimizer, max_epochs=remaining_epochs, min_lr=1e-6)

        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
        )

        val_loss, val_metrics, _, _ = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()
        elapsed = time.time() - t0

        val_macro_f1 = val_metrics["primary"]["macro_f1"]
        val_micro_f1 = val_metrics["diagnostic"]["micro_f1"]
        val_macro_auc = val_metrics["primary"]["macro_auc"]
        val_macro_kappa = val_metrics["primary"]["macro_kappa"]

        if "micro_f1" in monitor_low:
            current_score = val_micro_f1
        elif "auc" in monitor_low:
            current_score = val_macro_auc
        else:
            current_score = val_macro_f1

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_macro_f1,
            "val_micro_f1": val_micro_f1,
            "val_macro_auc": val_macro_auc,
            "val_macro_kappa": val_macro_kappa,
            "lr": current_lr,
            "time_sec": elapsed,
        }
        history.append(epoch_record)

        if csv_writer is not None:
            csv_writer.writerow([
                epoch,
                round(train_loss, 5),
                round(val_loss, 5),
                round(val_macro_f1, 5),
                round(val_micro_f1, 5),
                round(val_macro_auc, 5),
                round(val_macro_kappa, 5),
                round(current_lr, 8),
            ])
            csv_file.flush()

        logger.info(
            "Epoch %d/%d (%.1fs) | Train Loss: %.4f | Val Loss: %.4f | Val Macro F1@0.5: %.4f | Micro F1@0.5: %.4f | Macro AUC: %.4f | Kappa: %.4f | LR: %.2e",
            epoch, max_epochs, elapsed, train_loss, val_loss, val_macro_f1, val_micro_f1, val_macro_auc, val_macro_kappa, current_lr
        )

        # Early stopping logic based on monitored metric
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            epochs_no_improve = 0
            # Save checkpoint with clean primitives to avoid unpickling issues in torch >= 2.6
            clean_metrics = {
                "primary": val_metrics.get("primary", {}),
                "diagnostic": val_metrics.get("diagnostic", {}),
            }
            ckpt_payload = {
                "epoch": epoch,
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": clean_metrics,
                "val_macro_f1": val_macro_f1,
                "val_micro_f1": val_micro_f1,
                "val_macro_auc": val_macro_auc,
                "best_score": best_score,
                "monitor": monitor,
            }
            if config is not None:
                ckpt_payload["config"] = config
            torch.save(ckpt_payload, best_ckpt_path)
            logger.info("Saved new best checkpoint (%s: %.4f) to %s", metric_name, best_score, best_ckpt_path)
        else:
            epochs_no_improve += 1
            if epoch >= min_epochs and epochs_no_improve >= patience:
                logger.info("Early stopping triggered after %d epochs (best epoch %d with %s %.4f)", epoch, best_epoch, metric_name, best_score)
                break

    if csv_file is not None:
        csv_file.close()

    logger.info("Training completed. Best epoch: %d with %s: %.4f", best_epoch, metric_name, best_score)
    return {"history": history, "best_epoch": best_epoch, "best_score": best_score, "best_checkpoint": str(best_ckpt_path)}
