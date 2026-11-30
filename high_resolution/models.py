import torch
from torch import nn

from .layers import ExpressionDecoder, GCN


def student_assignments(embedding, centers, alpha=1.0):
    squared_distances = (embedding[:, None, :] - centers).pow(2).sum(dim=2)
    inv = 1.0 / ((1.0 + squared_distances / alpha) + 1e-8)
    weights = inv.pow((alpha + 1.0) / 2.0)
    return weights / weights.sum(dim=1, keepdim=True)


def target_distribution(q):
    weights = q.square() / q.sum(dim=0)
    return weights / weights.sum(dim=1, keepdim=True)


class ARAE(nn.Module):
    def __init__(self, genes, hidden1, hidden2, latent, n_clusters, threshold):
        super().__init__()
        self.GCN_emb = GCN(genes, hidden1, latent, similarity_threshold=threshold)
        self.gcn = GCN(genes, hidden1, latent)
        self.decoder = ExpressionDecoder(latent, hidden2, hidden1, genes)
        self.gcn_decoder = GCN(latent, hidden1, genes)
        self.cluster_layer = nn.Parameter(torch.empty(n_clusters, 2 * latent))
        nn.init.xavier_uniform_(self.cluster_layer)
        self.GCN_emb.reset_parameters()
        self.gcn.reset_parameters()
        self.gcn_decoder.reset_parameters()

    def forward(self, expression, graph, adjacency):
        sew = self.GCN_emb(expression, graph)
        ordinary = self.gcn(expression, graph)
        reconstruction = self.decoder(ordinary, adjacency)
        sew_reconstruction = self.gcn_decoder(sew, graph)
        embedding = torch.cat((ordinary, sew), dim=1)
        q = student_assignments(embedding, self.cluster_layer)
        return reconstruction, q, embedding, sew_reconstruction
