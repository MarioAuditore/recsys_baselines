"""Exact ranking over the active catalog using bounded score blocks."""

import numpy as np
import torch


def _select_topk(ids, scores, width):
    """Keep the best candidates under score-descending, ID-ascending order."""
    cutoff = scores.shape[1] - width
    # Full sorting is cheap when each score row is constant, and avoids repairing every tie.
    if cutoff > 0 and not np.all(scores == scores[:, :1]):
        # Partition on both sides of the cutoff to detect ties crossing the boundary.
        partition = np.argpartition(scores, (cutoff - 1, cutoff), axis=1)
        selected = partition[:, cutoff:]
        rows = np.arange(len(scores))
        boundary = scores[rows, partition[:, cutoff]]
        tied_rows = np.flatnonzero(boundary == scores[rows, partition[:, cutoff - 1]])
        for row in tied_rows:
            row_scores = scores[row]
            above = selected[row, row_scores[selected[row]] > boundary[row]]
            tied = np.flatnonzero(row_scores == boundary[row])
            remaining = width - len(above)
            lowest_ids = np.argpartition(ids[row, tied], remaining - 1)[:remaining]
            selected[row, : len(above)] = above
            selected[row, len(above) :] = tied[lowest_ids]
        ids = np.take_along_axis(ids, selected, axis=1)
        scores = np.take_along_axis(scores, selected, axis=1)

    order = np.lexsort((ids, -scores), axis=1)[:, :width]
    return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)


def _select_tensor_topk(ids, scores, width):
    if scores.shape[1] <= width:
        return ids, scores
    boundary = scores.topk(width, dim=1, sorted=False).values.amin(dim=1, keepdim=True)
    # Keep every score above the boundary and fill remaining slots by ID at the boundary.
    priority = ids.masked_fill(scores > boundary, -1)
    priority.masked_fill_(scores < boundary, torch.iinfo(ids.dtype).max)
    selected = priority.topk(width, dim=1, largest=False, sorted=False).indices
    return ids.gather(1, selected), scores.gather(1, selected)


def _rank_tensor_topk(ids, scores):
    by_id = ids.argsort(dim=1)
    scores = scores.gather(1, by_id)
    order = scores.argsort(dim=1, descending=True, stable=True)
    ranked = ids.gather(1, by_id.gather(1, order))
    return ranked.masked_fill(~scores.gather(1, order).isfinite(), -1)


def _seen_positions(candidates, users, seen):
    cols = [np.flatnonzero(np.isin(candidates, list(seen.get(int(user), ())))) for user in users]
    return np.repeat(np.arange(len(users)), [len(row) for row in cols]), np.concatenate(cols)


def exact_topk(
    model, history, users, k, user_batch_size=128, item_block_size=4096, filter_seen=False
):
    """Rank the active catalog by score, breaking ties by item ID.

    The output has one row per query with -1 in slots left empty by filtering.
    """
    if min(k, user_batch_size, item_block_size) < 1:
        raise ValueError("K and evaluation batch sizes must be positive")
    width = min(k, len(history.items))
    ranked = np.full((len(users), width), -1, dtype=np.int64)
    with torch.inference_mode():
        model.prepare_scoring(history)
        for start in range(0, len(users), user_batch_size):
            batch_users = users[start : start + user_batch_size]
            encoded = model.encode(batch_users, history)
            best_ids = best_scores = None
            finite = None
            for offset in range(0, len(history.items), item_block_size):
                candidates = history.items[offset : offset + item_block_size]
                values = model.score(encoded, candidates)
                shape = (len(batch_users), len(candidates))
                if filter_seen:
                    masked_rows, masked_cols = _seen_positions(
                        candidates, batch_users, history.seen
                    )
                if (
                    isinstance(values, torch.Tensor)
                    and values.is_cuda
                    and values.is_floating_point()
                ):
                    if values.shape != shape:
                        raise ValueError("Model must return finite [users,candidates] scores")
                    # Check raw scores and defer synchronizing the flag until the batch ends.
                    block_finite = torch.isfinite(values).all()
                    finite = block_finite if finite is None else finite & block_finite
                    if filter_seen and len(masked_cols):
                        values = values.clone()
                        rows = torch.as_tensor(masked_rows, device=values.device)
                        cols = torch.as_tensor(masked_cols, device=values.device)
                        values[rows, cols] = -torch.inf
                    ids = torch.as_tensor(candidates, device=values.device).expand(shape)
                    if best_ids is not None:
                        ids = torch.cat((best_ids, ids), dim=1)
                        values = torch.cat((best_scores, values), dim=1)
                    best_ids, best_scores = _select_tensor_topk(ids, values, width)
                    continue

                if isinstance(values, torch.Tensor):
                    values = values.detach().cpu().numpy()
                values = np.array(values, dtype=np.float64, copy=True)
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError("Model must return finite [users,candidates] scores")
                if filter_seen:
                    values[masked_rows, masked_cols] = -np.inf
                ids = np.broadcast_to(candidates, shape)
                if best_ids is not None:
                    ids = np.concatenate((best_ids, ids), axis=1)
                    values = np.concatenate((best_scores, values), axis=1)
                best_ids, best_scores = _select_topk(ids, values, width)

            if best_ids is None:
                continue
            if finite is not None:
                if not finite.item():
                    raise ValueError("Model must return finite [users,candidates] scores")
                best_ids = _rank_tensor_topk(best_ids, best_scores).cpu().numpy()
            else:
                best_ids[~np.isfinite(best_scores)] = -1
            ranked[start : start + len(batch_users)] = best_ids
    return ranked
