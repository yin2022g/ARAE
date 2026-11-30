import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from torch_sparse import SparseTensor

from .layers import GCN, ExpressionDecoder


def student_assignments(embedding, centers, alpha=1.0):
    squared_distances = (embedding[:, None, :] - centers).pow(2).sum(dim=2)
    inv = 1.0 / ((1.0 + squared_distances / alpha) + 1e-8)
    weights = inv.pow((alpha + 1.0) / 2.0)
    return weights / weights.sum(dim=1, keepdim=True)


def target_distribution(q):
    weights = q.square() / q.sum(dim=0)
    return weights / weights.sum(dim=1, keepdim=True)


class ARAE(nn.Module):
    def __init__(self, genes, hidden1, hidden2, latent, n_clusters, threshold,
                 proportion_dim, proportion_dropout):
        super().__init__()
        self.proportion_dropout = proportion_dropout
        self.GCN_emb = GCN(genes, hidden1, latent, similarity_threshold=threshold)
        self.gcn = GCN(genes, hidden1, latent)
        self.decoder = ExpressionDecoder(latent, hidden2, hidden1, genes)
        self.gcn_decoder = GCN(latent, hidden1, genes)
        self.cluster_layer = nn.Parameter(torch.empty(n_clusters, 2 * latent + 8))
        nn.init.xavier_uniform_(self.cluster_layer)
        self.weight1 = nn.Parameter(torch.empty(proportion_dim, 8))
        self.weight2 = nn.Parameter(torch.empty(8, proportion_dim))
        nn.init.xavier_uniform_(self.weight1)
        nn.init.xavier_uniform_(self.weight2)
        self.GCN_emb.reset_parameters()
        self.gcn.reset_parameters()
        self.gcn_decoder.reset_parameters()

    def forward(self, x, graph, adjacency, proportions):
        sew = self.GCN_emb(x, graph)
        ordinary = self.gcn(x, graph)
        reconstruction = self.decoder(ordinary, adjacency)
        sew_reconstruction = self.gcn_decoder(sew, graph)
        h = F.dropout(proportions, self.proportion_dropout, training=self.training)
        h = torch.mm(adjacency, torch.mm(h, self.weight1))
        p = F.dropout(h, self.proportion_dropout, training=self.training)
        proportion_reconstruction = torch.mm(adjacency, torch.mm(p, self.weight2))
        embedding = torch.cat((ordinary, sew, h), dim=1)
        q = student_assignments(embedding, self.cluster_layer)
        return reconstruction, q, embedding, sew_reconstruction, proportion_reconstruction


def train_embedding(features, adjacency, proportions, *, n_clusters, threshold, device,
                    epochs, hidden1, hidden2, latent, proportion_dropout, lr, weight_decay,
                    update_interval):
    x = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=device)
    if x.ndim != 2 or not (1 <= n_clusters <= len(x)):
        raise ValueError("Expected a spot-by-gene matrix and 1 <= n_clusters <= n_spots")
    if not sparse.issparse(adjacency) or adjacency.shape != (len(x), len(x)):
        raise ValueError("Expected a normalized sparse adjacency with one row per spot")
    if epochs < 1 or update_interval < 1:
        raise ValueError("epochs and update_interval must be positive")
    graph_csr = adjacency.tocsr(copy=True)
    graph_csr.sum_duplicates()
    graph_csr.eliminate_zeros()
    graph_csr.sort_indices()
    coo = graph_csr.tocoo()
    row = torch.as_tensor(coo.row, device=device, dtype=torch.long)
    col = torch.as_tensor(coo.col, device=device, dtype=torch.long)
    values = torch.as_tensor(coo.data, device=device, dtype=torch.float32)
    graph = SparseTensor(row=row, col=col, value=values, sparse_sizes=coo.shape)
    prop = torch.as_tensor(np.asarray(proportions), dtype=torch.float32, device=device)
    if prop.ndim != 2 or len(prop) != len(x) or prop.shape[1] < 1:
        raise ValueError("Expected aligned spot-by-cell-type proportions")
    matrix = torch.as_tensor(graph_csr.toarray(order="F"), device=device, dtype=torch.float32)
    model = ARAE(x.shape[1], hidden1, hidden2, latent, n_clusters, threshold,
                 prop.shape[1], proportion_dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    with torch.no_grad():
        initial = model(x, graph, matrix, prop)[2]
        centers = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit(
            initial.cpu().numpy()).cluster_centers_
        model.cluster_layer.copy_(torch.as_tensor(centers, device=device))
    del initial

    for epoch in range(epochs):
        if epoch % update_interval == 0:
            with torch.no_grad():
                target = target_distribution(model(x, graph, matrix, prop)[1])
        reconstruction, q, _, sew, prop_hat = model(x, graph, matrix, prop)
        expr_loss = F.mse_loss(reconstruction, x)
        sew_loss = F.mse_loss(sew, x)
        kl_loss = F.kl_div(q.log(), target, reduction="batchmean")
        prop_loss = F.mse_loss(prop_hat, prop)
        loss = 5.0 * expr_loss + 5.0 * kl_loss + 5.0 * sew_loss + 5.0 * prop_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        reconstruction, _, embedding, _, _ = model(x, graph, matrix, prop)
    return embedding.cpu().numpy(), reconstruction.cpu().numpy()
