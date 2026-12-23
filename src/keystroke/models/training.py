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
    optimizers = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}  # adam: weight decay is L2, added to the gradient
    if cfg["optimizer"] not in optimizers:
        raise ValueError(f"Unknown optimizer '{cfg['optimizer']}'")
    opt = optimizers[cfg["optimizer"]]
    if not cfg.get("no_decay_norm_bias", False):
        return opt(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # The authors' CoAtNet setup: no weight decay on norm layers and on biases (incl. the relative position bias)
    decay, no_decay = [], []
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            norm = isinstance(module, (nn.BatchNorm2d, nn.LayerNorm))
            (no_decay if norm or name.endswith("bias") else decay).append(p)
    return opt([{"params": decay, "weight_decay": cfg["weight_decay"]},
                {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"])


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    """Stepped once per epoch."""
    if cfg["scheduler"] == "cosine":  # no restarts: down for T_max epochs, then back up, and so on
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["scheduler_t0"], eta_min=cfg["min_lr"])
    if cfg["scheduler"] == "chained":
        # The authors' "chained" scheduler (their train_model.py), built from the same torch classes in the same
        # order so the learning rate follows theirs exactly: warm restarts every scheduler_t0 epochs chained
        # with a polynomial decay over poly_total_iters epochs. Their warm restarts use eta_min 0 (min_lr: 0.0).
        warm = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=cfg["scheduler_t0"], T_mult=cfg["scheduler_t_mult"], eta_min=cfg["min_lr"])
        poly = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=cfg["poly_total_iters"],
                                                     power=cfg["poly_power"])
        return torch.optim.lr_scheduler.ChainedScheduler([warm, poly])
    if cfg["scheduler"] != "cosine_warm_restarts":
        raise ValueError(f"Unknown scheduler '{cfg['scheduler']}'")
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg["scheduler_t0"], T_mult=cfg["scheduler_t_mult"], eta_min=cfg["min_lr"])


def resolve_batch_size(batch_size: int | str, n_train: int, task: str = "", saved: dict | None = None) -> int:
    """"auto" is the authors' rule: the largest power of two not above a tenth of the train clips,
    unless `saved` gives the batch size of their saved run for this task ("<subset>/<class_set>")."""
    if batch_size != "auto":
        return batch_size
    if task in (saved or {}):
        return saved[task]
    return 2 ** max((n_train // 10).bit_length() - 1, 0)


class EarlyStopping:
    """Tracks the best value of every metric in `stop_on` and of `best_metric`.

    `is_best`: best_metric improved this epoch (best.pt is saved). `done`: any metric in stop_on
    has not improved for `patience` epochs. Losses improve downwards, everything else upwards.
    """

    def __init__(self, best_metric: str, stop_on: list[str], patience: int):
        self.best_metric, self.stop_on, self.patience = best_metric, stop_on, patience
        self.best, self.bad, self.is_best = {}, {}, False

    def update(self, row: dict) -> None:
        for m in {self.best_metric, *self.stop_on}:
            improved = m not in self.best or (row[m] < self.best[m] if m.endswith("loss") else row[m] > self.best[m])
            if improved:
                self.best[m] = row[m]
            self.bad[m] = 0 if improved else self.bad[m] + 1
        self.is_best = self.bad[self.best_metric] == 0

    @property
    def done(self) -> bool:
        return any(self.bad.get(m, 0) >= self.patience for m in self.stop_on)

    def state_dict(self) -> dict:
        return {"best": dict(self.best), "bad": dict(self.bad)}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.bad = dict(state["best"]), dict(state["bad"])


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


def authors_loss(y_true: np.ndarray, probs: np.ndarray, batch_size: int) -> float:
    """The loss their validate() reports: the sum of the per-batch mean cross-entropies divided by the
    number of clips (batches of `batch_size` in loader order, the last one shorter). Their early
    stopping compares this value between epochs, so `train.val_loss: authors` uses it too."""
    nll = -np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))
    return float(sum(nll[i:i + batch_size].mean() for i in range(0, len(nll), batch_size)) / len(nll))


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
    # RNG states must be CPU ByteTensors; load_checkpoint(map_location=cuda) moves them to the GPU.
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    loader_generator.set_state(state["loader"].cpu())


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
