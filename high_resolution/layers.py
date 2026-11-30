import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_sparse import SparseTensor


class GCN(nn.Module):
    def __init__(self, in_features, hidden, out_features, similarity_threshold=None):
        super().__init__()
        self.threshold = similarity_threshold
        reweight = similarity_threshold is not None
        self.gc1 = GCNConv(in_features, hidden, add_self_loops=reweight, normalize=reweight)
        self.gc2 = GCNConv(hidden, out_features, add_self_loops=reweight, normalize=reweight)

    def reset_parameters(self):
        self.gc1.reset_parameters()
        self.gc2.reset_parameters()

    @torch.no_grad()
    def similarity_graph(self, features, graph):
        row, col, _ = graph.coo()
        chunk = max(1, 100_000_000 // features.size(1))
        if row.numel() and (features.size(1) > 512 or row.numel() > 500_000):
            scores = torch.cat([
                F.cosine_similarity(features[r], features[c])
                for r, c in zip(row.split(chunk), col.split(chunk))
            ])
        else:
            scores = F.cosine_similarity(features[row], features[col])
        keep = (scores >= self.threshold) & (row != col)
        return SparseTensor(row=row[keep], col=col[keep], value=scores[keep],
                            sparse_sizes=graph.sparse_sizes())

    def forward(self, x, graph):
        if self.threshold is not None:
            graph = self.similarity_graph(x, graph)
        hidden = self.gc1(x, graph)
        hidden = F.dropout(F.relu(hidden), p=0.1, training=self.training)
        if self.threshold is not None:
            graph = self.similarity_graph(hidden, graph)
        return self.gc2(hidden, graph)


class _GraphLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adjacency):
        return torch.spmm(adjacency, torch.mm(x, self.weight))


class ExpressionDecoder(nn.Module):
    def __init__(self, latent, hidden2, hidden1, genes):
        super().__init__()
        self.gnn_4 = _GraphLayer(latent, hidden2)
        self.gnn_5 = _GraphLayer(hidden2, hidden1)
        self.gnn_6 = _GraphLayer(hidden1, genes)

    def forward(self, z, adjacency):
        h = F.relu(self.gnn_4(z, adjacency))
        h = F.relu(self.gnn_5(h, adjacency))
        return self.gnn_6(h, adjacency)
