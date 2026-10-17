"""Copy run results, without checkpoints, from a run root into the repo so they can be committed.

Colab runs live on Google Drive (config, history, metrics, dashboards and checkpoints).
This copies every run folder except its checkpoints/ plus the run history
(dashboard.html, history.csv) into results/runs/, which is tracked by git.
Files in the destination are overwritten; nothing is deleted.

Usage:
    python scripts/sync_results.py --src /content/drive/MyDrive/acoustic-keystroke/runs [--dst results/runs]
"""

import argparse

from keystroke.eval.runs import export_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, help="run root with the full runs (e.g. on Drive)")
    parser.add_argument("--dst", default="results/runs", help="tracked folder in the repo")
    args = parser.parse_args()
    runs = export_results(args.src, args.dst)
    print(f"Copied {len(runs)} runs (without checkpoints) from {args.src} to {args.dst}")


if __name__ == "__main__":
    main()
