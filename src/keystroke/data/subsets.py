"""Select manifest rows for an experiment: subset (dataset + environments) x class set x split.

Two split schemes (`data.split_scheme` in configs/train.yaml):
  repo          the authors' split (random per key), column `split`
  time_ordered  same number of train/val/test clips per recording as `repo`, but the
                earliest presses (low `index`) go to train, then val, the last to test.
                Used to measure how much the random split leaks recording conditions.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from keystroke.data.labels import load_labels

SPLIT_SCHEMES = ("repo", "time_ordered")
SPLIT_ORDER = ("train", "val", "test")


def load_manifest(processed_dir: str | Path) -> pd.DataFrame:
    """manifest_processed.csv; its `row` column indexes waveforms.npy."""
    path = Path(processed_dir) / "manifest_processed.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/preprocess.py first")
    manifest = pd.read_csv(path, dtype={"key": str})
    manifest["split_time_ordered"] = time_ordered_split(manifest)
    return manifest


def time_ordered_split(manifest: pd.DataFrame) -> pd.Series:
    """Per recording (dataset, environment, key): keep the repo's split sizes, assign by press order."""
    out = pd.Series(index=manifest.index, dtype=object)
    for _, group in manifest.groupby(["dataset", "environment", "key"]):
        counts = group["split"].value_counts()
        labels = [s for s in SPLIT_ORDER for _ in range(counts.get(s, 0))]
        out[group.sort_values("index").index] = labels
    return out


def subset_parts(subset: dict) -> list[dict]:
    """The {dataset, environments} parts of a subset: itself, or its `include` list."""
    return subset["include"] if "include" in subset else [subset]


def select_rows(manifest: pd.DataFrame, subset: dict, class_set: str, split: str,
                labels_path: str | Path = "configs/labels.yaml", split_scheme: str = "repo") -> np.ndarray:
    """Row indices (into waveforms.npy) of one split of a subset, keeping only keys in class_set.

    `subset` is one entry of `subsets` in configs/data.yaml: {dataset: ..., environments: [...]},
    or {include: [{dataset: ..., environments: [...]}, ...]} to combine datasets.
    """
    if split_scheme not in SPLIT_SCHEMES:
        raise ValueError(f"split_scheme must be one of {SPLIT_SCHEMES}, got '{split_scheme}'")
    split_col = "split" if split_scheme == "repo" else "split_time_ordered"
    in_subset = pd.Series(False, index=manifest.index)
    for part in subset_parts(subset):
        known = set(manifest["environment"][manifest["dataset"] == part["dataset"]])
        unknown = set(part["environments"]) - known
        if unknown:
            raise ValueError(f"No {part['dataset']} rows for environments {sorted(unknown)}")
        in_subset |= (manifest["dataset"] == part["dataset"]) & manifest["environment"].isin(part["environments"])
    mask = (
        in_subset
        & (manifest[split_col] == split)
        & manifest["key"].isin(load_labels(class_set, labels_path))
    )
    return manifest.loc[mask, "row"].to_numpy()
