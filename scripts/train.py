"""Train the keystroke classifier (CoAtNet or MOAT) and evaluate it on the val split.

Reads a train config (default configs/train_coatnet3.yaml) + data.yaml + the features config it
names (`features_config`, configs/features_rasca.yaml: the authors' pipeline). Optimizer, scheduler,
early stopping (`train.stop_on`), best epoch (`train.best_metric`) and mixed precision all come from
the config. After training it loads the best epoch and evaluates every set in `evaluate.subsets` on val. The test split
is never read here: it is only for the final model (scripts/test.py). Everything is
logged to a run folder (eval/runs.py): config, per-epoch history, metrics, dashboards.

Checkpoints go to <run folder>/checkpoints/: last.pt (full state, for resuming) and
best.pt (weights of the epoch with the best `train.best_metric`). Both are written together,
every `train.checkpoint_every` epochs and at the end, so after a disconnect best.pt never comes
from an epoch that resuming drops. The best weights wait in memory in between.

Usage:
    python scripts/train.py [--config configs/train_coatnet3.yaml] [--set key=value ...]
    python scripts/train.py --resume results/local/<run_id>

--set changes one value of the train config for this run (recorded in the run's config.yaml), e.g.
    --set data.subset=public data.class_set=alnum36 run.name=repro_public_alnum36
A `features.` prefix changes the features config instead, e.g.
    --set features.augmentation.time_stretch.p=0
--resume continues a run from its last.pt with the config saved in that run folder.
--auto-resume (for Colab): if run.root holds an unfinished run with exactly this train and
features config (after --set) and a last.pt, continue it; otherwise start a new run. Rerunning
the same command after a disconnect therefore picks up where it stopped.
"""

import argparse
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import Subset

from keystroke.data.dataset import build_dataset, make_augment, make_normalizer
from keystroke.data.labels import load_labels
from keystroke.data.subsets import load_manifest
from keystroke.eval.checkpoint import check_training_split, evaluate_best, make_loader
from keystroke.eval.metrics import summary_metrics
from keystroke.eval.runs import Run, find_resumable
from keystroke.models import build_model, count_parameters
from keystroke.models.training import (EarlyStopping, load_checkpoint, make_loss, make_optimizer, make_scheduler,
                                       predict, resolve_batch_size, authors_loss, rng_state, save_checkpoint, seed_everything, set_rng_state,
                                       train_one_epoch)


def apply_overrides(train_cfg: dict, features_cfg: dict, overrides: list[str]) -> None:
    """--set a.b=value changes the train config; --set features.a.b=value changes the features config.

    value is parsed as YAML; the key must already exist (catches typos).
    """
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects key=value, got '{item}'")
        cfg, name, path = train_cfg, "the train config", key
        if key.startswith("features."):
            cfg, name, path = features_cfg, "the features config", key.removeprefix("features.")
        *parents, last = path.split(".")
        node = cfg
        for p in parents:
            if not isinstance(node, dict) or p not in node:
                raise KeyError(f"--set: '{key}' is not in {name}")
            node = node[p]
        if last not in node:
            raise KeyError(f"--set: '{key}' is not in {name}")
        node[last] = yaml.safe_load(value)


def train(run: Run) -> None:
    cfg, data_cfg, feat_cfg = run.config["train"], run.config["data"], run.config["features"]
    tr, dc = cfg["train"], cfg["data"]
    check_training_split(cfg["evaluate"]["split"])
    seed = cfg["run"]["seed"]
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tr["amp"]) and device.type == "cuda"

    processed = Path(data_cfg["processed_dir"])
    manifest = load_manifest(processed)
    labels = load_labels(dc["class_set"])
    normalizer = make_normalizer(feat_cfg, dc["subset"], dc["class_set"], dc["split_scheme"])
    # No generator: augmentation draws from torch's global RNG, which the DataLoader reseeds
    # in each worker every epoch from `loader_gen`. A fixed generator would be copied into
    # every worker unchanged and repeat the same shifts and masks each epoch.
    augment = make_augment(feat_cfg, seed)
    common = dict(manifest=manifest, subsets_cfg=data_cfg["subsets"], features_cfg=feat_cfg,
                  class_set=dc["class_set"], normalizer=normalizer, split_scheme=dc["split_scheme"])
    train_ds = build_dataset(subset=dc["subset"], split="train", augment=augment, **common)
    val_ds = build_dataset(subset=dc["subset"], split="val", **common)
    if dc.get("max_clips"):
        pick = torch.Generator().manual_seed(seed)
        train_ds, val_ds = (Subset(ds, torch.randperm(len(ds), generator=pick)[:dc["max_clips"]].tolist())
                            for ds in (train_ds, val_ds))

    loader_gen = torch.Generator().manual_seed(seed)
    workers = tr["num_workers"]
    batch_size = resolve_batch_size(tr["batch_size"], len(train_ds), f"{dc['subset']}/{dc['class_set']}",
                                    tr.get("batch_size_saved"))
    train_loader = make_loader(train_ds, batch_size, workers, device, shuffle=True, generator=loader_gen)
    val_loader = make_loader(val_ds, batch_size, workers, device)

    model = build_model(cfg["model"], len(labels)).to(device)
    optimizer, loss_fn = make_optimizer(model, tr), make_loss(tr)
    scheduler = make_scheduler(optimizer, tr)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    ckpt_dir = run.dir / "checkpoints"
    start_epoch, done = 1, False
    stopper = EarlyStopping(tr["best_metric"], tr["stop_on"], tr["early_stopping_patience"])
    if (ckpt_dir / "last.pt").exists():
        state = load_checkpoint(ckpt_dir / "last.pt", device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        set_rng_state(state["rng"], loader_gen)
        stopper.load_state_dict(state["stopper"])
        start_epoch, done = state["epoch"] + 1, state["done"]
        best_file = ckpt_dir / "best.pt"
        if best_file.exists() and load_checkpoint(best_file, torch.device("cpu"))["epoch"] > state["epoch"]:
            raise RuntimeError(f"{best_file} is newer than last.pt (epoch {state['epoch']}): the run was cut off "
                               "between writing the two; start a new run")
        run.rewind(state["epoch"])
        print(f"Resumed from epoch {state['epoch']} (best {tr['best_metric']} {stopper.best[tr['best_metric']]:.4f})")
    elif run.epochs:
        raise RuntimeError(f"{run.dir} has logged epochs but no checkpoints/last.pt; cannot resume")

    print(f"{cfg['model']['name']}: {count_parameters(model):,} parameters | device {device} | "
          f"train {len(train_ds)} clips, val {len(val_ds)} clips, {len(labels)} classes, batch size {batch_size}")
    run.set_training(parameters=count_parameters(model), batch_size=batch_size, train_clips=len(train_ds),
                     val_clips=len(val_ds), classes=len(labels), best_metric=tr["best_metric"],
                     stop_on=list(tr["stop_on"]), patience=tr["early_stopping_patience"], max_epochs=tr["max_epochs"])

    best_state = None  # weights of a new best epoch, written to best.pt at the next checkpoint

    def checkpoint(epoch: int) -> None:
        nonlocal best_state
        if best_state is not None:  # before last.pt: a resume from last.pt then never finds a newer best.pt
            save_checkpoint(ckpt_dir / "best.pt", best_state)
            best_state = None
        save_checkpoint(ckpt_dir / "last.pt", {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "stopper": stopper.state_dict(), "done": done, "rng": rng_state(loader_gen)})

    for epoch in range(start_epoch, tr["max_epochs"] + 1):
        if done:
            break
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        fit = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, amp)
        scheduler.step()
        y_val, p_val = predict(model, val_loader, device, amp)
        val = summary_metrics(y_val, p_val, cfg["evaluate"]["top_k"], cfg["evaluate"]["ece_bins"])
        k = f"top{cfg['evaluate']['top_k']}"
        if tr.get("val_loss", "mean") == "authors":  # their validate(): sum of batch means / clips
            val["loss"] = authors_loss(y_val, p_val, batch_size)
        row = dict(epoch=epoch, train_loss=fit["loss"], val_loss=val["loss"], train_top1=fit["top1"],
                      val_top1=val["top1"], **{f"val_{k}": val[k]}, val_f1_macro=val["f1_macro"],
                      lr=lr, epoch_time_s=round(time.time() - t0, 2))
        stopper.update(row)
        if stopper.is_best:
            best_state = {"epoch": epoch, "model": {name: w.detach().to("cpu", copy=True) for name, w in model.state_dict().items()}}
        done = stopper.done or epoch == tr["max_epochs"]
        run.set_training(save=False, epochs_without_improvement=dict(stopper.bad),
                         stopped="early stopping" if stopper.done else "max epochs" if done else None)
        run.log_epoch(**row)
        print(f"epoch {epoch:4d}  train loss {fit['loss']:.4f} top1 {fit['top1']:.3f}  "
              f"val loss {val['loss']:.4f} top1 {val['top1']:.3f} {k} {val[k]:.3f}  "
              f"lr {lr:.2e}  {time.time() - t0:.1f}s" + ("  *" if stopper.is_best else ""))
        if done or epoch % tr["checkpoint_every"] == 0:
            checkpoint(epoch)
    if stopper.done:
        print(f"Early stopping: epochs without improvement {stopper.bad}")

    evaluate_best(run, cfg["evaluate"]["split"], device)  # never test: that is scripts/test.py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/train_coatnet3.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--features-config", help="default: `features_config` in the train config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a train config value")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue this run folder from its last.pt")
    parser.add_argument("--auto-resume", action="store_true",
                        help="continue the newest unfinished run with the same config, else start a new one")
    args = parser.parse_args()

    if args.resume:
        if args.set or args.auto_resume:
            parser.error("--resume cannot be combined with --set or --auto-resume: a resumed run keeps its own config")
        run = Run.resume(args.resume)
    else:
        train_cfg = yaml.safe_load(Path(args.config).read_text())
        features_cfg = yaml.safe_load(Path(args.features_config or train_cfg["features_config"]).read_text())
        apply_overrides(train_cfg, features_cfg, args.set)
        check_training_split(train_cfg["evaluate"]["split"])  # before a run folder is created
        found = (find_resumable(train_cfg["run"]["root"], train_cfg, features_cfg)
                 if args.auto_resume else None)
        if found:
            print(f"--auto-resume: continuing {found}")
            run = Run.resume(found)
        else:
            run = Run.start(train_cfg, yaml.safe_load(Path(args.data_config).read_text()), features_cfg)
    print(f"Run folder: {run.dir}")
    with run:
        train(run)


if __name__ == "__main__":
    main()
