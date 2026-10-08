"""Training building blocks used by scripts/train.py: optimizer, scheduler, one epoch,
prediction, and checkpoints that hold everything needed to resume a run exactly.

A checkpoint (`last.pt`) holds the model, optimizer, scheduler, AMP scaler, early-stopping
state and every random generator state, so a run cut off by a Colab disconnect continues
as if it had never stopped. `best.pt` holds only the model weights of the best epoch.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def make_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    if cfg["optimizer"] != "adamw":
        raise ValueError(f"Unknown optimizer '{cfg['optimizer']}'")
    if not cfg.get("no_decay_norm_bias", False):
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # The authors' CoAtNet setup: no weight decay on norm layers and on biases (incl. the relative position bias)
    decay, no_decay = [], []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            norm = isinstance(module, (nn.BatchNorm2d, nn.LayerNorm))
            (no_decay if norm or name.endswith("bias") else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"])


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    """Stepped once per epoch."""
    if cfg["scheduler"] != "cosine_warm_restarts":
        raise ValueError(f"Unknown scheduler '{cfg['scheduler']}'")
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg["scheduler_t0"], T_mult=cfg["scheduler_t_mult"], eta_min=cfg["min_lr"])


def make_loss(cfg: dict) -> nn.Module:
    if cfg["loss"] != "cross_entropy":
        raise ValueError(f"Unknown loss '{cfg['loss']}'")
    return nn.CrossEntropyLoss()


def train_one_epoch(model: nn.Module, loader, loss_fn: nn.Module, optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler, device: torch.device, amp: bool) -> dict:
    """Mean training loss and top-1 over the epoch (on augmented clips, in train mode)."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += len(y)
    return {"loss": total_loss / n, "top1": correct / n}


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """(true labels, softmax probabilities) for every clip in loader order."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


# --- checkpoints -------------------------------------------------------------

def rng_state(loader_generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_generator.get_state(),
    }


def set_rng_state(state: dict, loader_generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    loader_generator.set_state(state["loader"])


def save_checkpoint(path: str | Path, state: dict) -> None:
    """Write to a temporary file, then rename: a disconnect mid-write never leaves a broken checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    # weights_only=False: the checkpoint also holds numpy / python RNG states; we wrote it ourselves.
    return torch.load(path, map_location=device, weights_only=False)
