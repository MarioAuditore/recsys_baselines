"""UltraGCN's weighted user–item and item–item constraints."""

from torch.nn.functional import embedding, softplus


def ultragcn_loss(
    user_weights,
    item_weights,
    users,
    positive,
    negative,
    *,
    beta_u,
    beta_i,
    neighbors,
    neighbor_weights,
    config,
):
    """Compute weighted user–item and item–item constraints and embedding regularization."""
    u = embedding(users, user_weights)
    p = embedding(positive, item_weights)
    n = embedding(negative, item_weights)
    pos_score = (u * p).sum(-1)
    neg_score = (u[:, None, :] * n).sum(-1)
    pos_weight = config["w1"] + config["w2"] * beta_u[users] * beta_i[positive]
    neg_weight = config["w3"] + config["w4"] * beta_u[users, None] * beta_i[negative]
    # Sum over positive pairs and average the negatives for each pair.
    user_item = (
        pos_weight * softplus(-pos_score)
        + config["negative_weight"] * (neg_weight * softplus(neg_score)).mean(-1)
    ).sum()
    neighbor_emb = embedding(neighbors[positive], item_weights)
    neighbor_score = (u[:, None, :] * neighbor_emb).sum(-1)
    item_item = (neighbor_weights[positive] * softplus(-neighbor_score)).sum()
    penalty = (user_weights.square().sum() + item_weights.square().sum()) / 2
    return user_item + config["item_weight"] * item_item + config["regularization"] * penalty
