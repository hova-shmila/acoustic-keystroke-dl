import json

import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from keystroke.eval.checkpoint import check_final_test, check_training_split
from keystroke.eval.metrics import evaluate, summary_metrics, top_k_hits
from keystroke.eval.runs import Run, config_diff, export_results, find_resumable, load_runs

LABELS = ["a", "b", "c"]


def one_hot(pred, n=3, p=0.9):
    probs = np.full((len(pred), n), (1 - p) / (n - 1))
    probs[np.arange(len(pred)), pred] = p
    return probs


def test_summary_metrics_by_hand():
    y = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 0])
    m = summary_metrics(y, one_hot(pred), top_k=2, ece_bins=10)
    assert m["n"] == 5 and m["top1"] == pytest.approx(3 / 5)
    # precision a=1/2, b=2/3, c=0 ; recall a=1/2, b=1, c=0
    assert m["precision_macro"] == pytest.approx((1 / 2 + 2 / 3 + 0) / 3)
    assert m["recall_macro"] == pytest.approx((1 / 2 + 1 + 0) / 3)
    f1 = [0.5, 0.8, 0.0]
    assert m["f1_macro"] == pytest.approx(np.mean(f1))
    assert m["f1_weighted"] == pytest.approx((2 * 0.5 + 2 * 0.8 + 1 * 0) / 5)
    assert m["ece"] == pytest.approx(abs(0.6 - 0.9))
    assert m["loss"] == pytest.approx(-(3 * np.log(0.9) + 2 * np.log(0.05)) / 5)


def test_top_k_and_evaluate_breakdowns():
    y = np.array([0, 1, 2, 2])
    probs = np.array([[.6, .3, .1], [.6, .3, .1], [.1, .2, .7], [.5, .4, .1]])
    assert top_k_hits(y, probs, 2).tolist() == [True, True, True, False]
    env = np.array([True, True, False, False])
    r = evaluate(y, probs, LABELS, {"environment": {"x": env, "y": ~env}}, top_k=2, ece_bins=10)
    assert r["overall"]["top2"] == pytest.approx(0.75)
    assert r["groups"]["environment"]["x"]["top1"] == pytest.approx(0.5)
    assert np.array(r["confusion_matrix"]).sum() == 4
    assert {"true": "b", "pred": "a", "count": 1, "share_of_true": 1.0} in r["top_confusions"]
    assert [c["key"] for c in r["per_class"]] == LABELS


def _cfgs(root):
    train = yaml.safe_load(Path("configs/train_coatnet3.yaml").read_text())
    train["run"]["root"] = str(root)
    data = yaml.safe_load(Path("configs/data.yaml").read_text())
    feats = yaml.safe_load(Path("configs/features_rasca.yaml").read_text())
    return train, data, feats


def test_run_folder_and_history(tmp_path):
    train, data, feats = _cfgs(tmp_path)
    meta = pd.DataFrame({"sample_id": ["s0", "s1", "s2", "s3"], "environment": ["clean", "clean", "outdoor", "outdoor"],
                         "contrast_db": [20.0, 25.0, 5.0, 30.0]})
    with Run.start(train, data, feats) as run:
        for e, (vl, acc) in enumerate([(2.0, 0.4), (1.0, 0.6), (1.5, 0.5)], start=1):  # best epoch 2 by loss and by top-1
            run.log_epoch(epoch=e, train_loss=vl, val_loss=vl, val_top1=acc, lr=1e-3)
        run.log_eval("test", "rasca_all", "test", LABELS, np.array([0, 1, 2, 2]), one_hot(np.array([0, 1, 2, 0])), meta)
    d = run.dir
    for f in ["config.yaml", "run.json", "history.csv", "eval_test.json", "confusion_test.csv",
              "predictions_test.csv", "dashboard.html"]:
        assert (d / f).exists(), f
    info = json.loads((d / "run.json").read_text())
    assert info["status"] == "completed" and info["best_epoch"] == 2 and info["epochs_run"] == 3
    assert info["evals"]["test"]["weak"]["n"] == 1
    pred = pd.read_csv(d / "predictions_test.csv")
    assert list(pred.columns[:6]) == ["sample_id", "environment", "contrast_db", "true", "pred", "correct"]
    assert {"top1", "top3", "p1"} <= set(pred.columns)  # top_k capped at the number of classes
    assert (tmp_path / "dashboard.html").exists() and (tmp_path / "history.csv").exists()

    train["model"]["name"] = "other"
    with pytest.raises(RuntimeError):
        with Run.start(train, data, feats):
            raise RuntimeError("boom")
    runs = load_runs(tmp_path)
    assert [r["status"] for r in runs] == ["completed", "failed"]
    assert runs[1]["changed"] == ["train.model.name: coatnet -> other"]
    assert "boom" in runs[1]["error"]
    hist = pd.read_csv(tmp_path / "history.csv")
    assert len(hist) == 2 and "test.top1" in hist.columns


def test_config_diff_ignores_run_name():
    a = {"train": {"run": {"name": "x"}, "lr": 1}}
    b = {"train": {"run": {"name": "y"}, "lr": 2}}
    assert config_diff(a, b) == ["train.lr: 1 -> 2"]


def test_find_resumable(tmp_path):
    train, data, feats = _cfgs(tmp_path)
    assert find_resumable(tmp_path, train, feats) is None
    with Run.start(train, data, feats) as done:
        pass                                                  # completed: never resumed
    (done.dir / "checkpoints").mkdir()
    (done.dir / "checkpoints" / "last.pt").write_bytes(b"")
    cut = Run.start(train, data, feats)                       # left "running", as after a disconnect
    assert find_resumable(tmp_path, train, feats) is None            # no last.pt yet
    (cut.dir / "checkpoints").mkdir()
    (cut.dir / "checkpoints" / "last.pt").write_bytes(b"")
    assert find_resumable(tmp_path, train, feats) == cut.dir
    other = {**train, "run": {**train["run"], "root": "/elsewhere"}}
    assert find_resumable(tmp_path, other, feats) == cut.dir         # run.root is not part of the match
    changed = {**train, "model": {**train["model"], "name": "other"}}
    assert find_resumable(tmp_path, changed, feats) is None
    other_feats = {**feats, "normalization": {**feats["normalization"], "mode": "other"}}
    assert find_resumable(tmp_path, train, other_feats) is None  # the features config is part of the match


def test_export_results_skips_checkpoints(tmp_path):
    src, dst = tmp_path / "drive", tmp_path / "repo"
    train, data, feats = _cfgs(src)
    with Run.start(train, data, feats) as run:
        pass
    (run.dir / "checkpoints").mkdir()
    (run.dir / "checkpoints" / "last.pt").write_bytes(b"weights")
    assert export_results(src, dst) == [run.dir.name]
    copied = dst / run.dir.name
    assert (copied / "run.json").exists() and (copied / "config.yaml").exists()
    assert not (copied / "checkpoints").exists()
    assert (dst / "history.csv").exists() and (dst / "dashboard.html").exists()
    assert (run.dir / "checkpoints" / "last.pt").exists()  # the source keeps its checkpoints


def test_test_split_is_for_the_final_model_only(tmp_path):
    for cfg in ("train_coatnet3.yaml", "train_coatnet4.yaml"):
        check_training_split(yaml.safe_load(Path("configs", cfg).read_text())["evaluate"]["split"])
    with pytest.raises(ValueError):
        check_training_split("test")

    def finished(seed=0, lr=1e-4, class_set="alnum36", max_clips=None):
        train, data, feats = _cfgs(tmp_path)
        train["run"]["seed"], train["train"]["lr"] = seed, lr
        train["data"].update(class_set=class_set, max_clips=max_clips)
        with Run.start(train, data, feats) as run:
            pass
        return Run.open(run.dir)

    final = finished()
    check_final_test(final)
    final.mark_final_test()
    with pytest.raises(RuntimeError, match="already tested"):
        check_final_test(Run.open(final.dir))        # once per run
    check_final_test(finished(seed=1))               # another seed of the same model
    check_final_test(finished(class_set="all63"))    # another task
    with pytest.raises(RuntimeError, match="another model"):
        check_final_test(finished(lr=1e-3))          # a different model for the same task
    with pytest.raises(RuntimeError, match="smoke"):
        check_final_test(finished(max_clips=32))

