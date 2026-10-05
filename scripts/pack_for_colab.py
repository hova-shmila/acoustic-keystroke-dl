"""Bundle the processed data that training needs into one zip, to upload to Google Drive for Colab.

Colab never needs the raw audio: training reads only waveforms.npy,
manifest_processed.csv and the train stats. The zip keeps their paths relative
to processed_dir, so unzipping it into data/processed/ on Colab restores the layout.

Writes <processed_dir>/../colab/keystroke_data.zip (git-ignored, like all of data/).

Usage:
    python scripts/pack_for_colab.py [--config configs/data.yaml]
"""

import argparse
import zipfile
from pathlib import Path

import yaml

FILES = ["waveforms.npy", "manifest_processed.csv"]
DIRS = ["stats"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    processed = Path(yaml.safe_load(Path(args.config).read_text())["processed_dir"])
    members = [processed / f for f in FILES]
    for d in DIRS:
        members += sorted((processed / d).glob("*"))
    missing = [str(m) for m in members if not m.exists()]
    if missing or not any((processed / d).exists() for d in DIRS):
        raise FileNotFoundError(f"Missing {missing or DIRS}; run preprocess.py and compute_train_stats.py first")

    out = processed.parent / "colab" / "keystroke_data.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for m in members:
            zf.write(m, m.relative_to(processed).as_posix())
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(members)} files)")


if __name__ == "__main__":
    main()
