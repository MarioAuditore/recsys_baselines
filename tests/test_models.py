from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.losses import scalable_cross_entropy
from src.models import _MODEL_CLASSES, build_model
from src.models.neighbors import item_neighbors


@pytest.mark.parametrize("name", ["sasrec", "yambda50m_listens.sasrec", "lightgcn", "ultragcn"])
def test_neural_losses_and_checkpoint(prepared, make_config, name):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    cfg = make_config(name)
    model = build_model(history, cfg["model"])
    batch = next(model.training_batches(history, 3))
    objective_name = "next_item_loss" if cfg["model"]["name"] == "sasrec" else "objective"
    with patch.object(model, objective_name, wraps=getattr(model, objective_name)) as objective:
        loss = model.loss(*batch)
        objective.assert_called_once()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    restored = build_model(history, cfg["model"])
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        for m in (model, restored):
            m.prepare_scoring(history)
        a = model.score(model.encode(history.users, history), history.items)
        b = restored.score(restored.encode(history.users, history), history.items)
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("name", ["lightgcn", "ultragcn"])
def test_graph_model_factory_accepts_mps(prepared, make_config, name):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    config = make_config(name)["model"]
    model_class = _MODEL_CLASSES[name]
    with patch.object(
        model_class, "to", autospec=True, side_effect=lambda model, device: model
    ) as transfer:
        model = build_model(history, config, device="mps")
    transfer.assert_called_once_with(model, "mps")


@pytest.mark.parametrize(
    ("target", "message"),
    [
        (None, "dotted Python class path"),
        ("unknown_recommenders.CustomModel", "Could not resolve model._target_"),
        ("torch.zeros", "Could not resolve model._target_"),
        ("pathlib.Path", "must extend torch.nn.Module or Baseline"),
        ("torch.nn.Identity", "is missing methods"),
    ],
)
def test_invalid_model_target_has_a_clear_error(target, message):
    with pytest.raises(ValueError, match=message):
        build_model(None, {"name": "sasrec", "_target_": target})


@pytest.mark.parametrize(("model_length", "context_limit"), [(4, 4), (100, 8), (None, 8)])
def test_sasrec_eval_pads_to_batch_length_capped_by_training(
    prepared, make_config, model_length, context_limit
):
    dataset, _ = prepared
    history = dataset.history("train", 100)
    training = dataset.history("train", model_length)
    model = build_model(training, make_config()["model"])
    inputs, _ = next(model.training_batches(training, len(training.users)))
    assert inputs.shape[1] == context_limit
    model.prepare_scoring(history)
    users = history.users[:3]
    longest = max(len(history.sequence(user)) for user in users)
    sequences = torch.as_tensor(history.padded(users, context_limit))
    lengths = (sequences != model.pad_id).sum(1)

    with torch.inference_mode():
        expected = model(sequences)[torch.arange(len(users)), lengths - 1]
        with patch.object(model, "forward", wraps=model.forward) as forward:
            actual = model.encode(users, history)
        assert forward.call_args.args[0].shape == (len(users), min(longest, context_limit))
    torch.testing.assert_close(actual, expected)


def test_item_zero_and_padding(prepared, make_config):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    model = build_model(history, make_config()["model"])
    n = history.n_items
    inputs = torch.tensor([[0, 1, n], [2, n, n]])
    targets = torch.tensor([[1, 0, n], [0, n, n]])
    loss = model.loss(inputs, targets)
    loss.backward()
    assert model.item_embedding.weight.grad[0].abs().sum() > 0
    assert model.item_embedding.weight.grad[n].abs().sum() == 0
    assert torch.isfinite(model(inputs)).all()
    model.eval()
    changed = inputs.clone()
    changed[0, 1] = 3
    torch.testing.assert_close(model(inputs)[0, 0], model(changed)[0, 0])


def test_sce_all_classes_matches_ce():
    torch.manual_seed(1)
    x = torch.randn(5, 4, requires_grad=True)
    w = torch.randn(7, 4, requires_grad=True)
    targets = torch.tensor([0, 2, 3, 4, 6])
    projections = torch.randn(2, 4)
    actual = scalable_cross_entropy(
        x, targets, w, bucket_size_x=5, bucket_size_y=7, projections=projections
    )
    expected = F.cross_entropy(x @ w.T, targets)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, (x, w), retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (x, w))
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b)


def test_sce_subset_matches_manual_buckets():
    torch.manual_seed(2)
    x = torch.randn(6, 3, requires_grad=True)
    w = torch.randn(8, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 5])
    projections = torch.randn(3, 3)
    collected = {}
    for p in projections:
        xs = (x.detach() @ p).topk(3).indices
        ys = (w.detach() @ p).topk(4).indices
        for row in xs.tolist():
            candidates = ys[ys != targets[row]]
            logits = torch.cat([x[row] @ w[candidates].T, (x[row] * w[targets[row]]).sum().view(1)])
            ce = F.cross_entropy(logits[None], torch.tensor([len(candidates)]))
            collected.setdefault(row, []).append(ce)
    expected = torch.stack([torch.stack(losses).max() for losses in collected.values()]).mean()
    actual = scalable_cross_entropy(
        x, targets, w, bucket_size_x=3, bucket_size_y=4, projections=projections
    )
    torch.testing.assert_close(actual, expected)


def test_ultra_sparse_weights_match_dense(prepared):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    ids, weights = item_neighbors(history.matrix, 3, 2, "ultra", diagonal=True)
    a = (history.matrix.T @ history.matrix).toarray()
    d = a.sum(1)
    expected = a * np.sqrt(d[:, None] + 1) / d[:, None] / np.sqrt(d[None, :] + 1)
    for item in range(len(a)):
        selected = np.lexsort((np.arange(len(a)), -expected[item]))[:3]
        np.testing.assert_allclose(weights[item], expected[item, selected], rtol=1e-6)
        np.testing.assert_array_equal(ids[item], selected)
