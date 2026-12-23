"""Errors shared by model training and hyperparameter search."""


class InvalidHyperparameters(ValueError):
    """The selected model or training settings cannot be used for this fit."""
