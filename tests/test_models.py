from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from keystroke.eval.runs import Run
from keystroke.models import build_model, count_parameters
from keystroke.models.coatnet import CoAtNet, FeedForwardNetwork, RelativeAttention2d
from keystroke.models.training import (EarlyStopping, load_checkpoint, make_loss, make_optimizer, make_scheduler,
                                       resolve_batch_size, rng_state,
                                       save_checkpoint, seed_everything, set_rng_state, train_one_epoch)

TRAIN = {"loss": "cross_entropy", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.05,
         "scheduler": "cosine_warm_restarts", "scheduler_t0": 2, "scheduler_t_mult": 1, "min_lr": 1e-7}
# A tiny CoAtNet: same code path as the real models, fast on CPU.
MODEL = {"name": "coatnet", "params": {"blocks": [1, 1, 1, 1], "channels": [8, 8, 16, 32, 32]}}


def test_tiny_coatnet_output_shape():
    model = build_model(MODEL, n_classes=36)
    assert model(torch.zeros(2, 1, 64, 64)).shape == (2, 36)


def test_coatnet4_config_size():
    cfg = yaml.safe_load(Path("configs/train_coatnet4.yaml").read_text())
    model = build_model(cfg["model"], n_classes=36)
    assert count_parameters(model) == 133_573_596  # their coatnet_bigger2 (tested_architectures.ipynb), 36 classes


def test_chained_scheduler_matches_authors():
    """Same learning rates as their train_model.py, also after a resume from a saved state."""
    cfg = yaml.safe_load(Path("configs/train_coatnet4.yaml").read_text())["train"]
    def ours():
        opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=cfg["lr"])
        return opt, make_scheduler(opt, cfg)
    opt_t = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=cfg["lr"])
    theirs = torch.optim.lr_scheduler.ChainedScheduler([
        torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_t, T_0=20, T_mult=1),
        torch.optim.lr_scheduler.PolynomialLR(opt_t, total_iters=1500, power=0.7)])
    opt, sched = ours()
    lrs, ref = [], []
    for epoch in range(120):
        if epoch == 50:  # resume halfway, as after a Colab disconnect
            state = sched.state_dict()
            opt, sched = ours()
            sched.load_state_dict(state)
            opt.param_groups[0]["lr"] = opt_t.param_groups[0]["lr"]  # the optimizer state carries the lr
        lrs.append(opt.param_groups[0]["lr"]), ref.append(opt_t.param_groups[0]["lr"])
        opt.step(), sched.step(), opt_t.step(), theirs.step()
    assert lrs == pytest.approx(ref, rel=1e-12)
    assert max(lrs) == pytest.approx(1e-4) and min(lrs) < 1e-6


def test_moat3_window_config_size_and_shape():
    cfg = yaml.safe_load(Path("configs/train_moat3_window.yaml").read_text())
    model = build_model(cfg["model"], n_classes=63)
    assert count_parameters(model) == 117_240_055  # their moat "bigger_window" ("#116M"), 63 classes
    model.eval()
    assert model(torch.zeros(1, 1, 64, 64)).shape == (1, 63)


AUTHORS_MOAT = Path("data/raw/KeystrokeDetection/src/models/moat.py")


@pytest.mark.parametrize("window", [True, False])
def test_moat_matches_authors(window):
    """Their MOAT (timm blocks) with their weights gives the same outputs as ours: same layers, same names."""
    pytest.importorskip("timm")
    if not AUTHORS_MOAT.exists():
        pytest.skip("run scripts/fetch_data.py first")
    import importlib.util
    spec = importlib.util.spec_from_file_location("authors_moat", AUTHORS_MOAT)
    authors = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(authors)
    cfg = dict(img_size=64, in_channels=1, embed_dim=16, depths=[2, 2, 2, 2], channels=[16, 32, 64, 64],
               attn_drop=0.3, drop=0.3, use_window=window, window_size=16)
    theirs = authors.MOAT(num_classes=7, **cfg).eval()
    ours = build_model({"name": "moat", "params": cfg}, n_classes=7).eval()
    assert list(ours.state_dict()) == list(theirs.state_dict())
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(4, 1, 64, 64)
    with torch.no_grad():
        assert torch.allclose(ours(x), theirs(x), atol=1e-5)


def test_moat_initial_weights_match_authors():
    """With the same seed, our MOAT starts from exactly their weights: same layers built in the same order,
    timm's trunc_normal_ for the attention bias tables, then Kaiming in their init_linear order."""
    pytest.importorskip("timm")
    if not AUTHORS_MOAT.exists():
        pytest.skip("run scripts/fetch_data.py first")
    import importlib.util
    spec = importlib.util.spec_from_file_location("authors_moat", AUTHORS_MOAT)
    authors = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(authors)
    cfg = dict(img_size=64, in_channels=1, embed_dim=16, depths=[2, 2, 2, 2], channels=[16, 32, 64, 64],
               attn_drop=0.3, drop=0.3, use_window=True, window_size=16)

    def init_linear(m):  # their src/utils/train_eval.py
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            torch.nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)

    torch.manual_seed(0)
    theirs = authors.MOAT(num_classes=7, **cfg)
    theirs.apply(init_linear)
    torch.manual_seed(0)
    ours = build_model({"name": "moat", "params": {**cfg, "kaiming_init": True}}, n_classes=7)
    t, o = theirs.state_dict(), ours.state_dict()
    assert list(t) == list(o)
    for name in t:
        assert torch.equal(t[name], o[name]), name


def test_authors_val_loss_is_sum_of_batch_means_over_clips():
    from keystroke.models.training import authors_loss
    torch.manual_seed(0)
    logits, y = torch.randn(123, 63), torch.randint(0, 63, (123,))
    expected = sum(torch.nn.functional.cross_entropy(logits[i:i + 32], y[i:i + 32]).item()
                   for i in range(0, 123, 32)) / 123
    got = authors_loss(y.numpy(), torch.softmax(logits, 1).numpy(), 32)
    assert abs(got - expected) < 1e-5


def test_coatnet3_config_size_and_shape():
    cfg = yaml.safe_load(Path("configs/train_coatnet3.yaml").read_text())
    model = build_model(cfg["model"], n_classes=36)
    assert count_parameters(model) == pytest.approx(76.4e6, rel=0.001)  # the paper's CoAtNet-3
    model.eval()
    assert model(torch.zeros(1, 1, 64, 64)).shape == (1, 36)  # a batch of one keeps its batch axis


def test_coatnet_authors_layout_same_parameters():
    small = dict(n_classes=5, blocks=[1, 1, 1, 1], channels=[8, 16, 32, 64, 128])
    a, b = CoAtNet(**small), CoAtNet(**small, authors_layout=True)
    assert [(k, v.shape) for k, v in a.state_dict().items()] == [(k, v.shape) for k, v in b.state_dict().items()]


def test_feed_forward_acts_per_position():
    ffn = FeedForwardNetwork(64, dropout=0.0).eval()
    x = torch.randn(1, 64, 4, 4)
    y = x.clone()
    y[0, :, 0, 0] += 1.0
    changed = (ffn(x) - ffn(y)).abs().sum(dim=1)[0] > 0
    assert changed[0, 0] and changed.sum() == 1


def test_attention_tokens_are_positions():
    """With q = k = 0 and no position bias, attention is a plain average over positions: every
    position gets the same output. The authors' reshapes mix positions and channels, so not there."""
    for layout, same in ((False, True), (True, False)):
        att = RelativeAttention2d(64, 64, 4, dropout=0.0, authors_layout=layout).eval()
        with torch.no_grad():
            for lin in (att.to_q, att.to_k):
                lin.weight.zero_(), lin.bias.zero_()
            att.relative_bias.zero_()
        out = att.attend(torch.randn(2, 64, 4, 4)).flatten(2)
        assert torch.allclose(out, out[:, :, :1].expand_as(out), atol=1e-6) == same


def test_no_decay_norm_bias_groups():
    model = CoAtNet(n_classes=5, blocks=[1, 1, 1, 1], channels=[8, 16, 32, 64, 128])
    opt = make_optimizer(model, {**TRAIN, "no_decay_norm_bias": True})
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == TRAIN["weight_decay"] and no_decay["weight_decay"] == 0.0
    names = {id(p): n for n, p in model.named_parameters()}
    # no decay: norm weights and biases (1-d) and the relative position bias tables
    assert all(p.dim() == 1 or names[id(p)].endswith("relative_bias") for p in no_decay["params"])
    assert all(not names[id(p)].endswith("bias") and p.dim() > 1 for p in decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_authors_training_rules():
    assert [resolve_batch_size("auto", n) for n in (2358, 2755, 580)] == [128, 256, 32]
    assert resolve_batch_size(16, 2358) == 16
    saved = {"public/all63": 128}
    assert resolve_batch_size("auto", 2755, "public/all63", saved) == 128
    assert resolve_batch_size("auto", 2258, "public/alnum36", saved) == 128
    stop = EarlyStopping("val_top1", ["val_loss", "val_top1"], patience=2)
    best = []
    for loss, acc in [(2.0, 0.1), (3.0, 0.2), (4.0, 0.3)]:  # accuracy still rises, the loss does not
        stop.update({"val_loss": loss, "val_top1": acc})
        best.append(stop.is_best)
    assert best == [True, True, True] and stop.done
    model = build_model(MODEL, n_classes=3)
    cfg = {**TRAIN, "optimizer": "adam", "scheduler": "cosine", "scheduler_t0": 20}
    opt = make_optimizer(model, cfg)
    assert type(opt) is torch.optim.Adam and opt.param_groups[0]["weight_decay"] == 0.05
    sched = make_scheduler(opt, cfg)
    for _ in range(20):
        opt.step(), sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-7)


def test_unknown_model_name():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model({"name": "nope"}, n_classes=3)


def _setup(tmp_path):
    """A tiny model + data whose training uses every random source (shuffle, dropout, augmentation)."""
    seed_everything(0)
    data = TensorDataset(torch.randn(24, 1, 64, 64), torch.randint(0, 3, (24,)))
    gen = torch.Generator().manual_seed(0)
    loader = DataLoader(data, batch_size=8, shuffle=True, generator=gen)
    model = build_model(MODEL, n_classes=3)
    opt = make_optimizer(model, TRAIN)
    return model, opt, make_scheduler(opt, TRAIN), torch.amp.GradScaler("cpu", enabled=False), loader, gen


def _epoch(model, opt, sched, scaler, loader):
    train_one_epoch(model, loader, make_loss(TRAIN), opt, scaler, torch.device("cpu"), amp=False)
    sched.step()


def test_resume_from_checkpoint_matches_uninterrupted_training(tmp_path):
    model, opt, sched, scaler, loader, gen = _setup(tmp_path)
    for _ in range(3):
        _epoch(model, opt, sched, scaler, loader)
    expected = {k: v.clone() for k, v in model.state_dict().items()}

    model, opt, sched, scaler, loader, gen = _setup(tmp_path)
    _epoch(model, opt, sched, scaler, loader)
    save_checkpoint(tmp_path / "last.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                           "scheduler": sched.state_dict(), "rng": rng_state(gen)})
    torch.manual_seed(123)  # a fresh process would start from other random states

    model, opt, sched, scaler, loader, gen = _setup(tmp_path)
    state = load_checkpoint(tmp_path / "last.pt", torch.device("cpu"))
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    set_rng_state(state["rng"], gen)
    for _ in range(2):
        _epoch(model, opt, sched, scaler, loader)
    for k, v in model.state_dict().items():
        assert torch.equal(v, expected[k]), k
    assert not (tmp_path / "last.pt.tmp").exists()


def test_run_resume_and_rewind(tmp_path):
    cfg = {"run": {"name": "r", "root": str(tmp_path), "seed": 0},
           "data": {"subset": "s", "class_set": "alnum36", "split_scheme": "repo"},
           "model": {"name": "coatnet"}, "evaluate": {}}
    features = {"normalization": {"mode": "per_clip"}}
    run = Run.start(cfg, {}, features)
    for epoch, loss in [(1, 2.0), (2, 1.0), (3, 1.5)]:
        run.log_epoch(epoch=epoch, val_loss=loss)
    run.finish("stopped")

    resumed = Run.resume(run.dir)
    assert resumed.info["status"] == "running" and len(resumed.info["resumed"]) == 1
    assert len(resumed.epochs) == 3
    resumed.rewind(1)
    assert resumed.info["epochs_run"] == 1 and resumed.info["best_epoch"] == 1
    resumed.log_epoch(epoch=2, val_loss=0.5)
    assert resumed.info["best_epoch"] == 2 and resumed.info["best_val_loss"] == 0.5
