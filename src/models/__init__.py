"""Resolve built-in and external models for training, tuning and evaluation."""

from hydra.utils import get_class
from torch import nn

from src.models.baselines import Baseline, ItemKNN, MostPopular, PureSVD, Random
from src.models.graph import LightGCN, UltraGCN
from src.models.sasrec import SASRec

_MODEL_CLASSES = {
    "sasrec": SASRec,
    "lightgcn": LightGCN,
    "ultragcn": UltraGCN,
    "random": Random,
    "mostpopular": MostPopular,
    "itemknn": ItemKNN,
    "puresvd": PureSVD,
}


def resolve_model_class(config):
    """Resolve the configured class without constructing a model."""
    if "_target_" in config:
        target = config["_target_"]
        if not isinstance(target, str) or "." not in target:
            raise ValueError("model._target_ must be a dotted Python class path")
        try:
            model_class = get_class(target)
        except (ImportError, ValueError) as error:
            raise ValueError(f"Could not resolve model._target_ {target!r}: {error}") from error
        if not issubclass(model_class, (nn.Module, Baseline)):
            raise ValueError(f"model._target_ {target!r} must extend torch.nn.Module or Baseline")
        return model_class

    name = config["name"]
    model_class = _MODEL_CLASSES.get(name)
    if model_class is None:
        raise ValueError(f"Unknown model {name}")
    return model_class


def build_model(history, config, seed=42, device="cpu"):
    """Construct the configured recommender using the shared constructor contract."""
    model_class = resolve_model_class(config)
    analytic = issubclass(model_class, Baseline)
    target = config.get("_target_")
    model_options = (
        config if target is None else {k: v for k, v in config.items() if k != "_target_"}
    )
    model = (
        model_class(history, model_options, seed)
        if analytic
        else model_class(history, model_options)
    )
    if target is not None:
        required = ("prepare_scoring", "encode", "score")
        required += ("fit",) if analytic else ("training_batches", "loss")
        missing = [method for method in required if not callable(getattr(model, method, None))]
        if missing:
            raise ValueError(f"model._target_ {target!r} is missing methods: {', '.join(missing)}")
    return model if analytic else model.to(device)


__all__ = [
    "SASRec",
    "LightGCN",
    "UltraGCN",
    "Random",
    "MostPopular",
    "PureSVD",
    "ItemKNN",
    "build_model",
    "resolve_model_class",
]
