"""Copy finished runs' best.pt from a Drive download to the local weights folder.

Colab keeps each run's checkpoints on Google Drive (RUN_ROOT/<run_id>/checkpoints/), because a
disconnected run resumes from last.pt. Once a run is finished, download from drive.google.com
either the run folder, several run folders, the whole runs folder (Drive gives a .zip), or just
its best.pt, and point this script at what you downloaded. It copies each best.pt to
<weights_root>/<run_id>/best.pt (`weights_root` in configs/data.yaml), where scripts/test.py
finds it. last.pt is never copied: delete it from Drive once the run is completed.

Each copy is checked against the committed run (results/runs/<run_id>/run.json, so `git pull`
first): the run must be completed, and the checkpoint's epoch must equal the run's best epoch.

Usage:
    python scripts/fetch_weights.py ~/Downloads/runs-20261128T101010Z-001.zip
    python scripts/fetch_weights.py ~/Downloads/20261128-101500_coatnet3_repro
    python scripts/fetch_weights.py ~/Downloads/best.pt --run 20261128-101500_coatnet3_repro
"""

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import torch
import yaml


def run_id_of(parts: tuple[str, ...]) -> str | None:
    """.../<run_id>/checkpoints/best.pt or .../<run_id>/best.pt -> run_id."""
    parents = [p for p in parts[:-1] if p]
    if parents and parents[-1] == "checkpoints":
        parents = parents[:-1]
    return parents[-1] if parents else None


def install(src: Path, run_id: str, runs_dir: Path, weights_root: Path, overwrite: bool) -> str:
    info_path = runs_dir / run_id / "run.json"
    if not info_path.exists():
        return f"skipped {run_id}: not in {runs_dir} (git pull first?)"
    info = json.loads(info_path.read_text())
    if info["status"] != "completed":
        return f"skipped {run_id}: status is '{info['status']}', not completed"
    epoch = torch.load(src, map_location="cpu", weights_only=False).get("epoch")
    if epoch != info["best_epoch"]:
        return f"skipped {run_id}: checkpoint is from epoch {epoch}, but the run's best epoch is {info['best_epoch']}"
    dst = weights_root / run_id / "best.pt"
    if dst.exists() and not overwrite:
        return f"kept {run_id}: {dst} already exists (--overwrite to replace)"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    return f"copied {run_id} (epoch {epoch}) -> {dst}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", type=Path, help="downloaded .zip files, folders or best.pt files")
    parser.add_argument("--run", help="run id, for a single best.pt whose path does not contain it")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"), help="committed run folders")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"), help="for `weights_root`")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    weights_root = Path(yaml.safe_load(args.data_config.read_text())["weights_root"])

    messages = []
    for source in args.sources:
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as z, tempfile.TemporaryDirectory() as tmp:
                for name in (n for n in z.namelist() if PurePosixPath(n).name == "best.pt"):
                    run_id = args.run or run_id_of(PurePosixPath(name).parts)
                    if not run_id:
                        messages.append(f"skipped {source}:{name}: no run id in the path (use --run)")
                        continue
                    out = Path(tmp) / "best.pt"
                    with z.open(name) as f, open(out, "wb") as g:
                        shutil.copyfileobj(f, g)
                    messages.append(install(out, run_id, args.runs_dir, weights_root, args.overwrite))
        else:
            files = [source] if source.is_file() else sorted(source.rglob("best.pt"))
            for path in files:
                run_id = args.run or run_id_of(path.resolve().parts)
                if not run_id or run_id == "checkpoints":
                    messages.append(f"skipped {path}: no run id in the path (use --run)")
                    continue
                messages.append(install(path, run_id, args.runs_dir, weights_root, args.overwrite))
    print("\n".join(messages) if messages else "No best.pt found in " + ", ".join(map(str, args.sources)))


if __name__ == "__main__":
    main()
