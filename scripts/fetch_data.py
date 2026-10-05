"""Download the R-ASCA / Harrison data from the authors' GitHub repo at a pinned commit.

Downloads <source.url>/archive/<source.commit>.zip and extracts the whole repo
(data in R-ASCA/, reference code in src/) into <source.dest>, so raw_root in
configs/data.yaml points inside it. Skips the download when <source.dest> already
holds that commit. Works the same locally and on Colab; needs no git.

Usage:
    python scripts/fetch_data.py [--config configs/data.yaml]
"""

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

MARKER = ".source_commit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    src = yaml.safe_load(Path(args.config).read_text())["source"]
    dest, commit = Path(src["dest"]), src["commit"]
    marker = dest / MARKER
    if marker.exists() and marker.read_text().strip() == commit:
        print(f"{dest} already at commit {commit[:7]}; nothing to do")
        return

    url = f"{src['url'].rstrip('/')}/archive/{commit}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "repo.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, archive)
        if dest.exists():
            shutil.rmtree(dest)
        with zipfile.ZipFile(archive) as zf:
            top = zf.namelist()[0].split("/")[0] + "/"  # <repo>-<commit>/
            n = 0
            for member in zf.infolist():
                rel = member.filename[len(top):]
                if not rel or member.is_dir() or Path(rel).name == ".DS_Store":
                    continue
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
                n += 1
    marker.write_text(commit + "\n")
    print(f"Extracted {n} files to {dest} (commit {commit[:7]})")


if __name__ == "__main__":
    main()
