"""Bayesian Personalized Ranking on user-specific positive/negative scores."""

from torch.nn.functional import embedding, softplus


def bpr_loss(positive_scores, negative_scores):
    """Average the pairwise loss for one positive and several negatives per user."""
    return softplus(negative_scores - positive_scores[:, None]).mean()


def regularized_bpr_loss(
    user_emb,
    item_emb,
    users,
    positive,
    negative,
    *,
    raw_user_weights,
    raw_item_weights,
    config,
):
    """Rank using propagated embeddings and regularize the raw batch embeddings."""
    u, p, n = user_emb[users], item_emb[positive], item_emb[negative]
    ranking = bpr_loss((u * p).sum(-1), (u[:, None, :] * n).sum(-1))
    penalty = (
        embedding(users, raw_user_weights).square().sum()
        + embedding(positive, raw_item_weights).square().sum()
        + embedding(negative, raw_item_weights).square().sum() / negative.shape[1]
    ) / (2 * len(users))
    return ranking + config["regularization"] * penalty
