"""Fixed key -> class index mapping, read from configs/labels.yaml."""

from pathlib import Path

import yaml

CLASS_SETS = ("alnum36", "all63")


def load_labels(class_set: str, path: str | Path = "configs/labels.yaml") -> list[str]:
    """Ordered key names for a class set; the index of a key is its class id."""
    if class_set not in CLASS_SETS:
        raise ValueError(f"class_set must be one of {CLASS_SETS}, got '{class_set}'")
    keys = [str(k) for k in yaml.safe_load(Path(path).read_text())[class_set]]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate keys in {class_set}")
    return keys


def key_to_index(class_set: str, path: str | Path = "configs/labels.yaml") -> dict[str, int]:
    return {key: i for i, key in enumerate(load_labels(class_set, path))}
