"""Test the FINAL model on the test split. This is the only script that evaluates on test.

Run it once, after every setting was chosen on val. It refuses unfinished or smoke runs, a run
already tested, and a second model for the same task (training subset, class set, split scheme)
in the same run root. Other seeds of the same final model may be tested, each once.
Results are added to the run folder (eval_test_*.json, dashboards); run.json records when.

The weights are read from the run's checkpoints/ if it has them (local runs), else from
<weights_root>/<run_id>/best.pt (`weights_root` in configs/data.yaml; scripts/fetch_weights.py
copies them there from Drive). For a Colab run, test the copy in results/runs/ and commit it,
so the test results land in the dashboard on GitHub.

Usage:
    python scripts/test.py results/runs/<run_id> --final
"""

import argparse
from pathlib import Path

import torch
import yaml

from keystroke.eval import dashboard
from keystroke.eval.checkpoint import check_final_test, evaluate_best, find_best
from keystroke.eval.runs import Run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--final", action="store_true", help="confirm that this is the final model")
    parser.add_argument("--data-config", default="configs/data.yaml", help="for `weights_root`")
    args = parser.parse_args()
    if not args.final:
        parser.error("the test split is only for the final model; pass --final to confirm that this is it")
    run = Run.open(args.run_dir)
    check_final_test(run)
    weights_root = yaml.safe_load(Path(args.data_config).read_text()).get("weights_root")
    best = find_best(run, weights_root)
    print(f"Weights: {best}")
    evaluate_best(run, "test", torch.device("cuda" if torch.cuda.is_available() else "cpu"), best)
    run.mark_final_test()
    dashboard.render_history(run.dir.parent)


if __name__ == "__main__":
    main()
