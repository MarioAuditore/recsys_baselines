"""Checkpoints are trusted local artifacts, not a format for untrusted downloads."""

import random
import shutil
from pathlib import Path

import numpy as np
import torch

from src.artifacts import atomic_path, read_json


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(path, payload):
    with atomic_path(path, overwrite=True) as temporary:
        torch.save(payload, temporary)


def publish_checkpoint(path, source):
    """Atomically publish a second name for an already serialized checkpoint."""
    try:
        with atomic_path(path, overwrite=True) as temporary:
            temporary.unlink()
            temporary.hardlink_to(source)
    except OSError:
        with atomic_path(path, overwrite=True) as temporary:
            shutil.copyfile(source, temporary)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def checkpoint_dataset_path(configured_path, checkpoint):
    """Find a relocated split when a checkpoint still uses its old path."""
    path = Path(configured_path)
    if path != Path(checkpoint["config"]["dataset"]["path"]):
        return configured_path

    flat = path.parent.parent / path.name if path.parent.name == "variants" else path
    legacy = flat.with_name(f"{flat.name}_legacy")
    for candidate in dict.fromkeys((path, flat, legacy)):
        try:
            metadata = read_json(candidate / "metadata.json")
        except FileNotFoundError:
            continue
        if metadata["fingerprint"] == checkpoint["dataset_fingerprint"]:
            return str(candidate)
    return configured_path
