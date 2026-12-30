"""Evaluate a model by composing query selection, ranking, and metric calculation."""

import time

from src.artifacts import fingerprint
from src.evaluation.metrics import (
    arp_by_query,
    catalog_coverage,
    compute_metrics,
    ndcg,
    recall,
    target_ranks,
)
from src.evaluation.queries import build_queries
from src.evaluation.ranking import exact_topk


def _cutoffs(config):
    ks = sorted(set(config["ks"]))
    if not ks or min(ks) < 1:
        raise ValueError("ks must contain positive integers")
    return ks


def _rank_queries(model, dataset, history, split, config, k):
    protocol = config["protocol"]
    users, targets, support = build_queries(dataset, history, split, protocol)
    recommendations = exact_topk(
        model,
        history,
        users,
        k,
        config["user_batch_size"],
        config["item_block_size"],
        protocol == "next_new_item",
    )
    return users, targets, support, recommendations


def evaluate_selection_metric(model, dataset, history, split, config):
    """Compute one overall metric using only the ranks it requires."""
    selection = config["selection_metric"]
    metric, _, cutoff = selection.rpartition("@")
    k = next((k for k in _cutoffs(config) if str(k) == cutoff), None)
    if k is None or metric not in ("recall", "ndcg", "coverage", "arp"):
        raise ValueError(f"Unknown selection_metric {selection!r}; use a metric at a configured k")

    _, targets, _, recommendations = _rank_queries(model, dataset, history, split, config, k)
    if not len(targets):
        return None
    if metric == "coverage":
        return catalog_coverage(recommendations[recommendations >= 0], len(history.items))
    if metric == "arp":
        return arp_by_query(recommendations, history.popularity)
    ranks = target_ranks(recommendations, targets)
    return recall(ranks) if metric == "recall" else ndcg(ranks)


def evaluate_model(model, dataset, history, split, config):
    """Build evaluation queries, rank candidates, and return metrics with provenance."""
    start = time.perf_counter()
    ks = _cutoffs(config)
    protocol = config["protocol"]
    users, targets, support, recommendations = _rank_queries(
        model, dataset, history, split, config, ks[-1]
    )
    metrics, buckets = compute_metrics(
        recommendations, targets, history.popularity, ks, config["buckets"]
    )
    return {
        "eval_split": split,
        "protocol": {"name": protocol, "filter_seen": protocol == "next_new_item", "ks": ks},
        "evaluation_fingerprint": fingerprint(
            {
                "users": users.tolist(),
                "targets": targets.tolist(),
                "protocol": protocol,
                "fit": history.fingerprint,
            }
        ),
        "support": support,
        "metrics": metrics,
        "buckets": buckets,
        "catalog": {
            "n_items": history.n_items,
            "active_count": len(history.items),
            "fingerprint": fingerprint(history.items.tolist()),
        },
        "timing": {"evaluation_seconds": time.perf_counter() - start},
    }
