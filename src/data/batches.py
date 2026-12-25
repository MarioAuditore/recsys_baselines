"""Turn an effective history into sequential or pairwise training batches."""

import numpy as np
import torch


def sequence_batches(history, batch_size, device, target_start=None, *, target_mask=None):
    """Yield padded sequences with optional masking of ineligible targets."""
    users = history.users.copy()
    np.random.shuffle(users)
    if target_start is not None:
        target_mask = history.events.timestamp.to_numpy() >= target_start
    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        sequences = [history.training_sequence(user) for user in batch_users]
        length = max(map(len, sequences)) - 1
        inputs = np.full((len(batch_users), length), history.n_items, dtype=np.int64)
        targets = inputs.copy()
        for row, (user, seq) in enumerate(zip(batch_users, sequences, strict=True)):
            size = len(seq) - 1
            inputs[row, :size], targets[row, :size] = seq[:-1], seq[1:]
            if target_mask is not None:
                stop = history.offsets[user + 1]
                eligible = target_mask[stop - size : stop]
                targets[row, :size][~eligible] = history.n_items
        if (targets != history.n_items).any():
            yield torch.as_tensor(inputs, device=device), torch.as_tensor(targets, device=device)


def sample_negatives(users, history, count, distribution="uniform", alpha=0.75):
    """Draw unseen active items with replacement for each user."""
    if count < 1 or distribution not in ("uniform", "popularity"):
        raise ValueError("Invalid negative sampling configuration")
    if not len(users):
        return np.empty((0, count), dtype=np.int64)

    items = history.items
    matrix = history.matrix
    users = np.asarray(users, dtype=np.intp)
    starts, stops = matrix.indptr[users], matrix.indptr[users + 1]
    saturated = np.flatnonzero(stops - starts == len(items))
    if len(saturated):
        raise ValueError(f"User {users[saturated[0]]} has no unobserved negative candidates")

    probabilities = None
    if distribution == "popularity":
        probabilities = history.popularity[items].astype(float) ** alpha
        total = probabilities.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Invalid negative sampling probabilities")
        probabilities /= total
        cumulative = probabilities.cumsum()
        cumulative /= cumulative[-1]

    def draw(size):
        if probabilities is None:
            return np.random.choice(items, size=size)
        return items[np.searchsorted(cumulative, np.random.random_sample(size), side="right")]

    result = draw((len(users), count)).astype(np.int64, copy=False)
    for sample, start, stop in zip(result, starts, stops, strict=True):
        observed = matrix.indices[start:stop]
        invalid = np.isin(sample, observed)
        for _ in range(10):
            if not invalid.any():
                break
            sample[invalid] = draw(int(invalid.sum()))
            invalid = np.isin(sample, observed)
        if invalid.any():
            allowed = ~np.isin(items, observed)
            weights = probabilities[allowed] if probabilities is not None else None
            if weights is not None:
                weights = weights / weights.sum()
            sample[invalid] = np.random.choice(items[allowed], int(invalid.sum()), p=weights)
    return result


def graph_batches(history, batch_size, device, sampling, target_start=None, *, target_mask=None):
    """Yield (users, positives, negatives) for eligible events in the target window."""
    events = history.events
    if target_start is not None:
        target_mask = events.timestamp.to_numpy() >= target_start
    if target_mask is not None:
        events = events[target_mask]
    # Saturated users cannot yield a valid pairwise training example.
    degrees = np.diff(history.matrix.indptr)
    events = events[degrees[events.user_id.to_numpy()] < len(history.items)]
    pairs = events[["user_id", "item_id"]].to_numpy()
    np.random.shuffle(pairs)
    for start in range(0, len(pairs), batch_size):
        users, positive = pairs[start : start + batch_size].T
        negative = sample_negatives(users, history, **sampling)
        yield tuple(torch.as_tensor(value, device=device) for value in (users, positive, negative))
