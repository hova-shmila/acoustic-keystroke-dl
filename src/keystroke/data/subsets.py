"""Select manifest rows for an experiment: subset (dataset + environments) x class set x split."""

from pathlib import Path

import numpy as np
import pandas as pd

from keystroke.data.labels import load_labels


def load_manifest(processed_dir: str | Path) -> pd.DataFrame:
    """manifest_processed.csv; its `row` column indexes waveforms.npy."""
    path = Path(processed_dir) / "manifest_processed.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/preprocess.py first")
    return pd.read_csv(path, dtype={"key": str})


def select_rows(manifest: pd.DataFrame, subset: dict, class_set: str, split: str,
                labels_path: str | Path = "configs/labels.yaml") -> np.ndarray:
    """Row indices (into waveforms.npy) of one split of a subset, keeping only keys in class_set.

    `subset` is one entry of `subsets` in configs/data.yaml:
    {dataset: ..., environments: [...]}.
    """
    known = set(manifest["environment"][manifest["dataset"] == subset["dataset"]])
    unknown = set(subset["environments"]) - known
    if unknown:
        raise ValueError(f"No {subset['dataset']} rows for environments {sorted(unknown)}")
    mask = (
        (manifest["dataset"] == subset["dataset"])
        & manifest["environment"].isin(subset["environments"])
        & (manifest["split"] == split)
        & manifest["key"].isin(load_labels(class_set, labels_path))
    )
    return manifest.loc[mask, "row"].to_numpy()
