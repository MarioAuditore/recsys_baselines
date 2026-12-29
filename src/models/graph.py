"""LightGCN propagation and UltraGCN constraints over the common training history."""

from functools import partial

import numpy as np
import torch
from scipy import sparse
from torch import nn

from src.data.batches import graph_batches
from src.losses.bpr import regularized_bpr_loss
from src.losses.ultragcn import ultragcn_loss
from src.models.neighbors import item_neighbors


def torch_sparse(matrix):
    coo = matrix.tocoo()
    return torch.sparse_coo_tensor(
        np.vstack([coo.row, coo.col]),
        coo.data,
        coo.shape,
        dtype=torch.float32,
        check_invariants=True,
    ).coalesce()


class GraphModel(nn.Module):
    def __init__(self, history, config):
        super().__init__()
        self.config = config
        self.users = nn.Embedding(history.n_users, config["embedding_dim"])
        self.items = nn.Embedding(history.n_items, config["embedding_dim"])
        nn.init.normal_(self.users.weight, std=config["init_std"])
        nn.init.normal_(self.items.weight, std=config["init_std"])
        self._cached = None

    def train(self, mode=True):
        if mode:
            self._cached = None
        return super().train(mode)

    def representations(self):
        return self.users.weight, self.items.weight

    def training_batches(self, history, batch_size, target_start=None, *, target_mask=None):
        return graph_batches(
            history,
            batch_size,
            self.users.weight.device,
            self.config["sampling"],
            target_start,
            target_mask=target_mask,
        )

    def prepare_scoring(self, history):
        self.eval()
        with torch.no_grad():
            self._cached = tuple(value.detach() for value in self.representations())

    def encode(self, users, history):
        return self._cached[0][torch.as_tensor(users, device=self.users.weight.device)]

    def score(self, encoded, items):
        return encoded @ self._cached[1][torch.as_tensor(items, device=encoded.device)].T


class LightGCN(GraphModel):
    def __init__(self, history, config):
        super().__init__(history, config)
        loss_config = config["loss"]
        if loss_config["name"] != "bpr":
            raise ValueError("LightGCN supports bpr")
        self.objective = partial(regularized_bpr_loss, config=loss_config)
        matrix = history.matrix
        adjacency = sparse.bmat([[None, matrix], [matrix.T, None]], format="csr")
        degree = np.asarray(adjacency.sum(1)).ravel()
        inv = np.zeros_like(degree)
        inv[degree > 0] = degree[degree > 0] ** -0.5
        normalized = sparse.diags(inv) @ adjacency @ sparse.diags(inv)
        self.register_buffer("adjacency", torch_sparse(normalized), persistent=False)
        self.n_users = history.n_users

    def representations(self):
        x = torch.cat([self.users.weight, self.items.weight])
        total = x
        for _ in range(self.config["layers"]):
            x = torch.sparse.mm(self.adjacency, x)
            total = total + x
        total = total / (self.config["layers"] + 1)
        return total[: self.n_users], total[self.n_users :]

    def loss(self, users, positive, negative):
        user_emb, item_emb = self.representations()
        return self.objective(
            user_emb,
            item_emb,
            users,
            positive,
            negative,
            raw_user_weights=self.users.weight,
            raw_item_weights=self.items.weight,
        )


class UltraGCN(GraphModel):
    def __init__(self, history, config):
        super().__init__(history, config)
        loss_config = config["loss"]
        if loss_config["name"] != "ultragcn":
            raise ValueError("UltraGCN requires its constraint objective")
        self.objective = partial(ultragcn_loss, config=loss_config)
        matrix = history.matrix
        ud, id_ = np.asarray(matrix.sum(1)).ravel(), np.asarray(matrix.sum(0)).ravel()
        beta_u = np.zeros_like(ud)
        beta_u[ud > 0] = np.sqrt(ud[ud > 0] + 1) / ud[ud > 0]
        self.register_buffer("beta_u", torch.from_numpy(beta_u), persistent=False)
        self.register_buffer("beta_i", torch.from_numpy(1 / np.sqrt(id_ + 1)), persistent=False)
        indices, weights = item_neighbors(
            matrix,
            config["neighbors"],
            config["block_size"],
            mode="ultra",
            diagonal=config["include_self"],
        )
        self.register_buffer("neighbors", torch.from_numpy(indices), persistent=False)
        self.register_buffer("neighbor_weights", torch.from_numpy(weights), persistent=False)

    def loss(self, users, positive, negative):
        return self.objective(
            self.users.weight,
            self.items.weight,
            users,
            positive,
            negative,
            beta_u=self.beta_u,
            beta_i=self.beta_i,
            neighbors=self.neighbors,
            neighbor_weights=self.neighbor_weights,
        )
