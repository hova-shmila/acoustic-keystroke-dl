"""Build one manifest CSV that lists every clip used by the project.

Reads the dataset layout from configs/data.yaml, walks
<raw_root>/<split>/<folder>/<key>/*.wav for every dataset folder listed there,
and writes <processed_dir>/manifest.csv. The raw files are never modified.

Usage:
    python scripts/build_manifest.py [--config configs/data.yaml]
"""

import argparse
import hashlib
import string
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml

ALNUM_KEYS = set(string.digits + string.ascii_lowercase)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def environment_for(file_stem: str, folder_env: str | None, prefixes: dict) -> str:
    """Folder name gives the environment; for Harrison it comes from the file prefix."""
    if folder_env is not None:
        return folder_env
    for prefix, env in prefixes.items():
        if file_stem.startswith(prefix + "_"):
            return env
    raise ValueError(f"No environment rule matches file '{file_stem}'")


def collect_rows(cfg: dict) -> list[dict]:
    raw_root = Path(cfg["raw_root"])
    if not raw_root.is_dir():
        raise FileNotFoundError(f"raw_root not found: {raw_root} (edit configs/data.yaml)")

    aliases = cfg.get("key_aliases", {})
    rows = []
    for dataset, spec in cfg["datasets"].items():
        prefixes = spec.get("file_prefixes", {})
        for folder, folder_env in spec["folders"].items():
            for split in cfg["splits"]:
                folder_dir = raw_root / split / folder
                if not folder_dir.is_dir():
                    raise FileNotFoundError(f"Missing folder: {folder_dir}")
                for key_dir in sorted(p for p in folder_dir.iterdir() if p.is_dir()):
                    raw_key = key_dir.name
                    key = aliases.get(raw_key, raw_key)
                    for wav in sorted(key_dir.glob("*.wav")):
                        info = sf.info(str(wav))
                        env = environment_for(wav.stem, folder_env, prefixes)
                        index = wav.stem.rsplit("_", 1)[-1]
                        rows.append({
                            "sample_id": f"{dataset}/{env}/{split}/{key}/{index}",
                            "path": str(wav.resolve()),
                            "dataset": dataset,
                            "environment": env,
                            "split": split,
                            "key": key,
                            "raw_key": raw_key,
                            "index": index,
                            "is_alphanumeric": key in ALNUM_KEYS,
                            "n_samples": info.frames,
                            "sample_rate": info.samplerate,
                            "channels": info.channels,
                            "duration": round(info.duration, 6),
                            "md5": file_md5(wav),
                        })
    return rows


def check(df: pd.DataFrame) -> None:
    dup_ids = df["sample_id"][df["sample_id"].duplicated()]
    if len(dup_ids):
        raise ValueError(f"Duplicate sample_id values, e.g. {dup_ids.iloc[0]}")

    dup_md5 = df[df["md5"].duplicated(keep=False)]
    if len(dup_md5):
        print(f"WARNING: {len(dup_md5)} clips share identical audio (same md5):")
        print(dup_md5[["sample_id", "md5"]].sort_values("md5").to_string(index=False))


def summarize(df: pd.DataFrame) -> None:
    print(f"\nTotal clips: {len(df)}\n")
    counts = df.pivot_table(index=["dataset", "environment"], columns="split",
                            values="sample_id", aggfunc="count", fill_value=0)
    counts = counts[[s for s in ["train", "val", "test"] if s in counts.columns]]
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())

    print("\nKeys per dataset:", df.groupby("dataset")["key"].nunique().to_dict())
    print("Sample rates:", sorted(df["sample_rate"].unique().tolist()))
    print("Channels:", sorted(df["channels"].unique().tolist()))
    print("Length (samples) min/median/max:",
          df["n_samples"].min(), int(df["n_samples"].median()), df["n_samples"].max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    df = pd.DataFrame(collect_rows(cfg))
    check(df)

    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "manifest.csv"
    df.to_csv(out_path, index=False)

    summarize(df)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
