"""One folder per training run, and the history of all runs.

    <run.root>/<run_id>/       (results/local locally, Drive on Colab; results/runs in git)
        config.yaml              train + data + features + labels configs, git commit, versions
        run.json                 status, timing, best epoch, headline metrics (kept up to date)
        history.csv              one row per epoch, whatever the training loop logs
        eval_<name>.json         every metric of one evaluation set (eval/metrics.py)
        confusion_<name>.csv     confusion matrix, rows = true key, columns = predicted key
        predictions_<name>.csv   per clip: ids, environment, contrast, true key, top-k keys + probs
        dashboard.html           this run
    <run.root>/history.csv       one row per run: settings, headline metrics, what changed
    <run.root>/dashboard.html    all runs, for comparing experiments

Usage in a training script:

    with Run.start(train_cfg, data_cfg, features_cfg) as run:
        for epoch in ...:
            run.log_epoch(epoch=epoch, train_loss=..., val_loss=..., ...)
        run.log_eval("val_rasca_all", subset, split, labels, y_true, probs, meta)
    # status becomes "completed", or "failed" (with the error) if an exception escapes

To continue a run that was cut off: `Run.resume(run_dir)`, then `run.rewind(epoch)` to the
epoch of the checkpoint resumed from (scripts/train.py --resume does both).
"""

import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from keystroke.eval import dashboard
from keystroke.eval.metrics import evaluate

IGNORED_IN_DIFF = ("train.run.name", "train.run.root")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": git("rev-parse", "HEAD") or None,
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _versions() -> dict:
    import torch
    import torchaudio
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": str(np.__version__), "torch": str(torch.__version__), "torchaudio": str(torchaudio.__version__),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def flatten(d: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}; lists are kept as values."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_diff(old: dict, new: dict) -> list[str]:
    """Readable 'key: old -> new' lines for settings that differ (environment info excluded)."""
    a, b = flatten({k: old.get(k, {}) for k in ("train", "data", "features")}), \
        flatten({k: new.get(k, {}) for k in ("train", "data", "features")})
    return [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b))
            if k not in IGNORED_IN_DIFF and a.get(k) != b.get(k)]


def find_resumable(root: str | Path, train_cfg: dict, features_cfg: dict) -> Path | None:
    """Newest unfinished run under root with the same train config (run.root aside), the same
    features config and a last.pt.

    A run cut off by a Colab disconnect never reaches __exit__, so it stays "running".
    """
    def key(train: dict, features: dict) -> tuple[dict, dict]:
        return {k: v for k, v in flatten(train).items() if k != "run.root"}, flatten(features)

    want = key(train_cfg, features_cfg)
    for path in sorted(Path(root).glob("*/run.json"), reverse=True):  # run ids start with the start time
        info = json.loads(path.read_text())
        if info["status"] == "completed" or not (path.parent / "checkpoints" / "last.pt").exists():
            continue
        saved = yaml.safe_load((path.parent / "config.yaml").read_text())
        if key(saved["train"], saved["features"]) == want:
            return path.parent
    return None


def export_results(src: str | Path, dst: str | Path) -> list[str]:
    """Copy every run folder under src to dst without its checkpoints, plus the run history
    (dashboard.html, history.csv). Used to publish Colab runs (on Drive) to git; checkpoints
    stay where they are. Overwrites files in dst, deletes nothing. Returns the run ids copied.
    """
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.parent for p in src.glob("*/run.json"))
    for run_dir in runs:
        shutil.copytree(run_dir, dst / run_dir.name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("checkpoints", "*.pt", "*.tmp"))
    for name in ("dashboard.html", "history.csv"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    return [p.name for p in runs]


class Run:
    def __init__(self, run_dir: Path, config: dict, info: dict):
        self.dir, self.config, self.info = run_dir, config, info
        self.epochs: list[dict] = []

    # --- lifecycle -----------------------------------------------------------

    @classmethod
    def start(cls, train_cfg: dict, data_cfg: dict, features_cfg: dict,
              labels_path: str | Path = "configs/labels.yaml") -> "Run":
        root = Path(train_cfg["run"]["root"])
        name = train_cfg["run"]["name"]
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        run_dir = root / run_id
        suffix = 2
        while run_dir.exists():
            run_dir = root / f"{run_id}-{suffix}"
            suffix += 1
        run_dir.mkdir(parents=True)

        config = {
            "train": train_cfg, "data": data_cfg, "features": features_cfg,
            "labels": yaml.safe_load(Path(labels_path).read_text()),
            "git": _git_info(), "versions": _versions(),
        }
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        info = {
            "run_id": run_dir.name, "name": name, "status": "running",
            "started": _now(), "finished": None, "duration_s": None,
            "epochs_run": 0, "best_epoch": None, "best_val_loss": None,
            "settings": {
                "model": train_cfg["model"]["name"],
                "subset": train_cfg["data"]["subset"],
                "class_set": train_cfg["data"]["class_set"],
                "split_scheme": train_cfg["data"]["split_scheme"],
                "normalization": features_cfg["normalization"]["mode"],
                "seed": train_cfg["run"]["seed"],
            },
            "git_commit": config["git"]["commit"], "git_dirty": config["git"]["dirty"],
            "device": config["versions"]["device"],
            "evals": {}, "error": None,
        }
        run = cls(run_dir, config, info)
        run._save()
        dashboard.render_history(root)
        return run

    @classmethod
    def open(cls, run_dir: str | Path) -> "Run":
        """Open a finished run folder to add evaluations; status and timing are left as they are."""
        run_dir = Path(run_dir).resolve()
        if not (run_dir / "run.json").exists():
            raise FileNotFoundError(f"{run_dir} is not a run folder (no run.json)")
        return cls(run_dir, yaml.safe_load((run_dir / "config.yaml").read_text()),
                   json.loads((run_dir / "run.json").read_text()))

    def mark_final_test(self) -> None:
        """Record that this run is a final model that was tested (scripts/test.py)."""
        self.info["final_test"] = {"at": _now(), **_git_info()}
        self._save()

    @classmethod
    def resume(cls, run_dir: str | Path) -> "Run":
        """Reopen an existing run folder (e.g. after a Colab disconnect); its config.yaml is kept as is."""
        run_dir = Path(run_dir)
        if not (run_dir / "run.json").exists():
            raise FileNotFoundError(f"{run_dir} is not a run folder (no run.json)")
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        info = json.loads((run_dir / "run.json").read_text())
        run = cls(run_dir, config, info)
        hist = run_dir / "history.csv"
        if hist.exists() and hist.stat().st_size:
            run.epochs = pd.read_csv(hist).to_dict("records")
        info.update(status="running", error=None, finished=None)
        info.setdefault("resumed", []).append({"at": _now(), **_git_info()})
        run._save()
        dashboard.render_history(run_dir.parent)
        return run

    def rewind(self, last_epoch: int) -> None:
        """Drop epochs logged after `last_epoch` (the checkpoint resumed from) and recompute the best epoch."""
        self.epochs = [e for e in self.epochs if e["epoch"] <= last_epoch]
        pd.DataFrame(self.epochs).to_csv(self.dir / "history.csv", index=False)
        self._update_best()
        self._save()

    def _update_best(self) -> None:
        """Best epoch by train.best_metric (default val_loss); best_val_loss is the loss at that epoch."""
        metric = self.config["train"].get("train", {}).get("best_metric", "val_loss")
        rows = [e for e in self.epochs if e.get(metric) is not None and not pd.isna(e[metric])]
        pick = min if metric.endswith("loss") else max  # both keep the first of equal values
        best = pick(rows, key=lambda e: e[metric]) if rows else None
        loss = best.get("val_loss") if best else None
        self.info.update(epochs_run=len(self.epochs), best_epoch=int(best["epoch"]) if best else None,
                         best_val_loss=None if loss is None else float(loss))

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish("completed")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.finish("stopped", error="interrupted by user")
        else:
            self.finish("failed", error=f"{exc_type.__name__}: {exc}")
        return False  # never swallow the exception

    def finish(self, status: str = "completed", error: str | None = None) -> None:
        self.info.update(status=status, error=error, finished=_now())
        started = datetime.fromisoformat(self.info["started"])
        self.info["duration_s"] = round((datetime.now() - started).total_seconds(), 1)
        self._save()
        dashboard.render_history(self.dir.parent)

    # --- logging -------------------------------------------------------------

    def log_epoch(self, **values) -> None:
        """One row per epoch; include `epoch`, and `val_loss` to track the best epoch."""
        if "epoch" not in values:
            raise ValueError("log_epoch needs an 'epoch' value")
        self.epochs.append(values)
        pd.DataFrame(self.epochs).to_csv(self.dir / "history.csv", index=False)
        self._update_best()
        self._save()

    def set_training(self, save: bool = True, **values) -> None:
        """Facts about the training (parameters, batch size, clip counts, early-stopping state, ...) for the dashboards.
        save=False leaves writing to the next log call (one write per epoch)."""
        self.info.setdefault("training", {}).update(values)
        if save:
            self._save()

    def log_eval(self, name: str, subset: str, split: str, labels: list[str],
                 y_true: np.ndarray, probs: np.ndarray, meta: pd.DataFrame) -> dict:
        """Evaluate one set. `meta` is aligned with y_true and has sample_id, environment, contrast_db."""
        ev = self.config["train"]["evaluate"]
        y_true, probs = np.asarray(y_true), np.asarray(probs, dtype=np.float64)
        meta = meta.reset_index(drop=True)
        weak = (meta["contrast_db"] < ev["weak_contrast_db"]).to_numpy()
        groups = {
            "environment": {env: (meta["environment"] == env).to_numpy()
                            for env in sorted(meta["environment"].unique())},
            "contrast": {"weak": weak, "clear": ~weak},
        }
        result = evaluate(y_true, probs, labels, groups, ev["top_k"], ev["ece_bins"])
        result.update(name=name, subset=subset, split=split, weak_contrast_db=ev["weak_contrast_db"])
        (self.dir / f"eval_{name}.json").write_text(json.dumps(result, indent=1))
        pd.DataFrame(result["confusion_matrix"], index=labels, columns=labels).to_csv(
            self.dir / f"confusion_{name}.csv")

        k = min(ev["top_k"], probs.shape[1])
        top = np.argsort(-probs, axis=1)[:, :k]
        pred = meta[["sample_id", "environment", "contrast_db"]].copy()
        pred["true"] = [labels[i] for i in y_true]
        pred["pred"] = [labels[i] for i in top[:, 0]]
        pred["correct"] = top[:, 0] == y_true
        for j in range(k):
            pred[f"top{j + 1}"] = [labels[i] for i in top[:, j]]
            pred[f"p{j + 1}"] = np.round(probs[np.arange(len(probs)), top[:, j]], 5)
        pred.to_csv(self.dir / f"predictions_{name}.csv", index=False)

        self.info["evals"][name] = {
            "subset": subset, "split": split,
            "overall": result["overall"],
            "environment": {g: m.get("top1") for g, m in result["groups"]["environment"].items()},
            "weak": result["groups"]["contrast"]["weak"],
        }
        self._save()
        return result

    # --- internals -----------------------------------------------------------

    def _save(self) -> None:
        (self.dir / "run.json").write_text(json.dumps(self.info, indent=1))
        dashboard.render_run(self.dir)


def load_runs(root: str | Path) -> list[dict]:
    """run.json of every run under root, oldest first, each with its config and the diff to the previous run."""
    runs = []
    for path in sorted(Path(root).glob("*/run.json")):
        info = json.loads(path.read_text())
        cfg_path = path.parent / "config.yaml"
        info["config"] = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        runs.append(info)
    runs.sort(key=lambda r: r["started"])
    for prev, cur in zip([None] + runs[:-1], runs):
        cur["changed"] = config_diff(prev["config"], cur["config"]) if prev else []
    return runs


def history_table(runs: list[dict]) -> pd.DataFrame:
    """One row per run: settings and headline metrics of each evaluation set."""
    rows = []
    for r in runs:
        row = {"run_id": r["run_id"], "name": r["name"], "status": r["status"], "started": r["started"],
               "duration_s": r["duration_s"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
               **r["settings"], "git_commit": (r.get("git_commit") or "")[:7], "git_dirty": r.get("git_dirty"),
               "device": r.get("device"), "changed_vs_previous": "; ".join(r.get("changed", []))}
        for ev_name, ev in r.get("evals", {}).items():
            for metric, value in ev["overall"].items():
                row[f"{ev_name}.{metric}"] = value
            for env, value in ev["environment"].items():
                row[f"{ev_name}.top1.{env}"] = value
            row[f"{ev_name}.weak.top1"] = ev["weak"].get("top1")
            row[f"{ev_name}.weak.n"] = ev["weak"].get("n")
        rows.append(row)
    return pd.DataFrame(rows)
