"""Evaluate a run's best checkpoint on the evaluation sets of its config.

Training runs may only evaluate train or val (`check_training_split`). The test split is
read by scripts/test.py alone, for the final model (`check_final_test`).
"""

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from keystroke.data.dataset import build_dataset, make_normalizer
from keystroke.data.labels import load_labels
from keystroke.data.subsets import load_manifest
from keystroke.eval.runs import Run, flatten
from keystroke.models import build_model
from keystroke.models.training import load_checkpoint, predict

# Settings that do not change which model is tested: seeds of one final model may each be tested.
NOT_MODEL_SETTINGS = ("train.run.", "train.evaluate.", "train.train.num_workers", "train.train.checkpoint_every",
                      "data.weights_root")


EVAL_BATCH = 64  # does not change the results


def make_loader(ds, batch_size: int, num_workers: int, device: torch.device,
                shuffle: bool = False, generator: torch.Generator | None = None) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=num_workers > 0)


def check_training_split(split: str) -> None:
    if split not in ("train", "val"):
        raise ValueError(f"evaluate.split is '{split}': training runs evaluate on val. The test split is only "
                         "for the final model (scripts/test.py)")


def model_settings(config: dict) -> dict:
    """The settings that define a model: no seed, run name, paths or evaluation settings."""
    flat = flatten({k: config.get(k, {}) for k in ("train", "data", "features")})
    return {k: v for k, v in flat.items() if not k.startswith(NOT_MODEL_SETTINGS)}


def _task(config: dict) -> tuple:
    return tuple(config["train"]["data"][k] for k in ("subset", "class_set", "split_scheme"))


def check_final_test(run: Run) -> None:
    """Refuse a test evaluation that breaks "test only for the final model, once".

    One model per task (training subset, class set, split scheme) in a run root may be tested;
    other seeds of that same model are allowed, each once.
    """
    if run.info["status"] != "completed":
        raise RuntimeError(f"{run.dir.name} is '{run.info['status']}', not completed")
    if run.config["train"]["data"].get("max_clips"):
        raise RuntimeError("this is a smoke run (data.max_clips is set), not a final model")
    if "final_test" in run.info:
        raise RuntimeError(f"{run.dir.name} was already tested at {run.info['final_test']['at']}")
    for path in sorted(run.dir.parent.glob("*/run.json")):
        if path.parent == run.dir or "final_test" not in json.loads(path.read_text()):
            continue
        other = yaml.safe_load((path.parent / "config.yaml").read_text())
        if _task(other) == _task(run.config) and model_settings(other) != model_settings(run.config):
            raise RuntimeError(f"another model was already tested as final for {_task(other)}: {path.parent.name}")


def find_best(run: Run, weights_root: str | Path | None) -> Path:
    """best.pt of a run: in its own checkpoints/ (local and Drive runs), else <weights_root>/<run_id>/
    (runs copied into the repo without checkpoints; scripts/fetch_weights.py puts them there)."""
    candidates = [run.dir / "checkpoints" / "best.pt"]
    if weights_root:
        candidates.append(Path(weights_root) / run.dir.name / "best.pt")
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no best.pt for {run.dir.name}; looked in: " + ", ".join(map(str, candidates))
                            + ". Copy it from Drive with scripts/fetch_weights.py")


def evaluate_best(run: Run, split: str, device: torch.device, best_path: Path | None = None) -> None:
    """Load best.pt (default: the run's checkpoints/best.pt) and evaluate every `evaluate.subsets` set on `split`."""
    cfg, data_cfg, feat_cfg = run.config["train"], run.config["data"], run.config["features"]
    tr, dc, ev = cfg["train"], cfg["data"], cfg["evaluate"]
    processed = Path(data_cfg["processed_dir"])
    manifest, waves = load_manifest(processed), np.load(processed / "waveforms.npy")
    labels = load_labels(dc["class_set"])
    normalizer = make_normalizer(feat_cfg, dc["subset"], dc["class_set"], dc["split_scheme"], evaluation=True)
    model = build_model(cfg["model"], len(labels)).to(device)
    best = load_checkpoint(best_path or run.dir / "checkpoints" / "best.pt", device)
    model.load_state_dict(best["model"])
    by_row = manifest.set_index("row")
    for subset in ev["subsets"]:
        ds = build_dataset(manifest=manifest, waves=waves, subsets_cfg=data_cfg["subsets"], features_cfg=feat_cfg,
                           subset=subset, class_set=dc["class_set"], split=split, normalizer=normalizer,
                           split_scheme=dc["split_scheme"])
        loader = make_loader(ds, EVAL_BATCH, tr["num_workers"], device)
        y, probs = predict(model, loader, device, bool(tr["amp"]) and device.type == "cuda")
        meta = by_row.loc[ds.rows, ["sample_id", "environment", "contrast_db"]]
        o = run.log_eval(f"{split}_{subset}", subset, split, labels, y, probs, meta)["overall"]
        topk = f"top{ev['top_k']}"
        print(f"{split} {subset} (best epoch {best['epoch']}): {o['n']} clips  top1 {o['top1']:.3f}  "
              f"{topk} {o[topk]:.3f}  macro F1 {o['f1_macro']:.3f}")
