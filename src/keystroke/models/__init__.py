"""Key classifiers. `model.name` in configs/train.yaml picks one from MODELS;
`model.params` are passed to its constructor together with the number of classes."""

from torch import nn

from keystroke.models.coatnet import CoAtNet
from keystroke.models.small_cnn import SmallCNN

MODELS = {
    "small_cnn": SmallCNN,
    "coatnet": CoAtNet,
}


def build_model(model_cfg: dict, n_classes: int) -> nn.Module:
    name = model_cfg["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}', choose one of {sorted(MODELS)}")
    return MODELS[name](n_classes=n_classes, **(model_cfg.get("params") or {}))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
