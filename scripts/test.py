"""Test the FINAL model on the test split. This is the only script that evaluates on test.

Run it once, after every setting was chosen on val. It refuses unfinished or smoke runs, a run
already tested, and a second model for the same task (training subset, class set, split scheme)
in the same run root. Other seeds of the same final model may be tested, each once.
Results are added to the run folder (eval_test_*.json, dashboard); run.json records when.

Usage:
    python scripts/test.py <run folder> --final
"""

import argparse

import torch

from keystroke.eval import dashboard
from keystroke.eval.checkpoint import check_final_test, evaluate_best
from keystroke.eval.runs import Run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--final", action="store_true", help="confirm that this is the final model")
    args = parser.parse_args()
    if not args.final:
        parser.error("the test split is only for the final model; pass --final to confirm that this is it")
    run = Run.open(args.run_dir)
    check_final_test(run)
    if not (run.dir / "checkpoints" / "best.pt").exists():
        parser.error(f"{run.dir} has no checkpoints/best.pt (Colab runs keep their checkpoints on Drive)")
    evaluate_best(run, "test", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    run.mark_final_test()
    dashboard.render_history(run.dir.parent)


if __name__ == "__main__":
    main()
