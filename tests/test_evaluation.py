from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation import (
    build_queries,
    compute_metrics,
    evaluate_model,
    evaluate_selection_metric,
    exact_topk,
    popularity_buckets,
)
from src.evaluation.ranking import _rank_tensor_topk, _select_tensor_topk
from src.models import build_model
from src.models.baselines import MostPopular
from src.training import evaluate_checkpoint, run_training


def test_hand_computed_metrics():
    popularity = np.array([6, 3, 1])
    recs = np.array([[0, 2], [1, 0]])
    targets = np.array([2, 1])
    overall, buckets = compute_metrics(recs, targets, popularity, [1, 2])
    assert overall["recall@1"] == 0.5
    assert overall["recall@2"] == 1
    assert overall["ndcg@2"] == pytest.approx((1 / np.log2(3) + 1) / 2)
    assert overall["coverage@2"] == 1
    assert overall["arp@2"] == 4
    tail = buckets["groups"]["tail"]
    assert tail["metrics"]["recall@1"] == 0
    assert tail["metrics"]["ndcg@2"] == pytest.approx(1 / np.log2(3))
    assert tail["metrics"]["exposure_share@2"] == 0.25
    assert tail["metrics"]["arp@1"] is None


def test_empty_queries_and_buckets():
    overall, buckets = compute_metrics(
        np.empty((0, 1), dtype=int), np.array([], dtype=int), np.array([5]), [1]
    )
    assert all(value is None for value in overall.values())
    assert buckets["groups"]["mid"]["item_count"] == 0
    assert buckets["groups"]["mid"]["metrics"]["coverage@1"] is None


@pytest.mark.parametrize("protocol", ["next_item", "next_new_item"])
def test_selection_metrics_equal_full_evaluation_at_smaller_cutoff(protocol, monkeypatch):
    history = SimpleNamespace(
        users=np.arange(3),
        items=np.arange(5),
        n_items=5,
        popularity=np.array([5, 5, 5, 1, 1]),
        seen={0: {0}, 1: {1}, 2: {0, 1, 2, 3}},
        fingerprint="fit",
    )
    events = pd.DataFrame({"user_id": [0, 0, 1, 2], "item_id": [0, 2, 0, 4]})
    dataset = SimpleNamespace(split=lambda _: events, metadata={"splits": {"val": {}}})
    config = {
        "protocol": protocol,
        "ks": [2, 5],
        "buckets": 3,
        "user_batch_size": 2,
        "item_block_size": 2,
    }
    model = MostPopular(history, {"loss": None})
    model.fit(history)
    full = evaluate_model(model, dataset, history, "val", config)
    assert 0 < full["metrics"]["ndcg@2"] < 1

    def rank_to_selection_cutoff(model, history, users, k, *args):
        assert k == 2
        return exact_topk(model, history, users, k, *args)

    monkeypatch.setattr("src.evaluation.core.exact_topk", rank_to_selection_cutoff)
    for metric in ("recall@2", "ndcg@2", "coverage@2", "arp@2"):
        config["selection_metric"] = metric
        selected = evaluate_selection_metric(model, dataset, history, "val", config)
        assert selected == full["metrics"][metric]


@pytest.mark.parametrize("model", ["random", "mostpopular", "itemknn", "puresvd"])
def test_block_ranking_equal_to_dense(prepared, make_config, model):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    cfg = make_config(model)
    m = build_model(history, cfg["model"], 42)
    m.fit(history)
    full = exact_topk(m, history, history.users, 5, 100, 100)
    blocked = exact_topk(m, history, history.users, 5, 2, 3)
    np.testing.assert_array_equal(full, blocked)
    assert all(len(set(row)) == 5 for row in full)
    assert (full < history.n_items).all()


def test_repeat_target_is_not_masked(prepared):
    dataset, _ = prepared
    history = dataset.history("train", 6)
    users, targets, _ = build_queries(dataset, history, "test")
    assert len(users) > 0
    assert all(target in history.seen[user] for user, target in zip(users, targets))
    new_users, _, _ = build_queries(dataset, history, "test", "next_new_item")
    assert len(new_users) == 0


@pytest.mark.parametrize("block_size", [2, 4, 20])
@pytest.mark.parametrize(
    "device",
    [
        None,
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_partial_ranking_matches_full_sort_with_ties_and_seen_masks(block_size, device):
    items = np.array([4, 6, 1, 0, 7, 2, 3, 5])
    scores = np.array([[3, 2, 2, 2, 2, 1, 3, 2], [1] * 8, [2] * 8], dtype=float)
    seen = {0: {1, 3}, 1: {0, 2, 3, 4, 5, 6}, 2: set(items)}
    history = SimpleNamespace(items=items, seen=seen)
    users = np.arange(len(scores))

    class FixedScores:
        def prepare_scoring(self, history):
            pass

        def encode(self, users, history):
            return users

        def score(self, users, candidates):
            block = scores[np.ix_(users, candidates)]
            return block if device is None else torch.as_tensor(block, device=device)

    dense = scores[:, items].copy()
    for row, masked in seen.items():
        dense[row, np.isin(items, list(masked))] = -np.inf
    order = np.lexsort((np.broadcast_to(items, dense.shape), -dense), axis=1)[:, :3]
    expected = np.where(np.isfinite(np.take_along_axis(dense, order, axis=1)), items[order], -1)
    actual = exact_topk(
        FixedScores(), history, users, 3, item_block_size=block_size, filter_seen=True
    )
    np.testing.assert_array_equal(actual, expected)


def test_tensor_selection_matches_dense_sort_across_blocks():
    rng = np.random.default_rng(42)
    ids = np.stack([rng.permutation(23) for _ in range(6)])
    scores = rng.integers(-2, 3, size=ids.shape).astype(np.float32)
    scores[rng.random(ids.shape) < 0.4] = -np.inf
    scores[-1] = -np.inf
    for k in (1, 5, 23):
        best_ids = torch.empty((len(ids), 0), dtype=torch.long)
        best_scores = torch.empty((len(ids), 0))
        for start in range(0, ids.shape[1], 7):
            best_ids, best_scores = _select_tensor_topk(
                torch.cat((best_ids, torch.from_numpy(ids[:, start : start + 7])), dim=1),
                torch.cat((best_scores, torch.from_numpy(scores[:, start : start + 7])), dim=1),
                k,
            )
        order = np.lexsort((ids, -scores), axis=1)[:, :k]
        expected = np.take_along_axis(ids, order, axis=1)
        expected[~np.isfinite(np.take_along_axis(scores, order, axis=1))] = -1
        np.testing.assert_array_equal(_rank_tensor_topk(best_ids, best_scores).numpy(), expected)


def test_bucket_ties_are_deterministic():
    groups, _ = popularity_buckets(np.ones(6, dtype=int), 3)
    np.testing.assert_array_equal(groups, [0, 0, 1, 1, 2, 2])


def test_repeated_checkpoint_evaluation_preserves_saved_result(make_config):
    config = make_config("mostpopular")
    config["checkpoint"] = run_training(config)["best_checkpoint"]
    path = Path(config["output"]["path"])

    first = evaluate_checkpoint(config)
    saved = path.read_bytes()
    assert evaluate_checkpoint(config) == first
    assert path.read_bytes() == saved

    config["split"] = "val"
    with pytest.raises(FileExistsError):
        evaluate_checkpoint(config)
    assert path.read_bytes() == saved

    config["output"]["overwrite"] = True
    assert evaluate_checkpoint(config)["eval_split"] == "val"
    assert path.read_bytes() != saved
