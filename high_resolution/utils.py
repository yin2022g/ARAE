import os
import random

import matplotlib
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans
from torch.nn import functional as F
from torch_sparse import SparseTensor

from .models import ARAE, target_distribution

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_embedding(features, adjacency, *, n_clusters, threshold, device, epochs,
                    hidden1, hidden2, latent, lr, weight_decay, loss_weights,
                    update_interval):
    x = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=device)
    if x.ndim != 2 or not 1 <= n_clusters <= len(x):
        raise ValueError("Expected a bead-by-gene matrix and 1 <= n_clusters <= n_beads")
    if not sp.issparse(adjacency) or adjacency.shape != (len(x), len(x)):
        raise ValueError("Expected a normalized sparse adjacency with one row per bead")
    if epochs < 1 or update_interval < 1:
        raise ValueError("epochs and update_interval must be positive")
    expression_weight, sew_weight, kl_weight = loss_weights

    csr = adjacency.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    coo = csr.tocoo()
    row = torch.as_tensor(coo.row, device=device, dtype=torch.long)
    col = torch.as_tensor(coo.col, device=device, dtype=torch.long)
    values = torch.as_tensor(coo.data, device=device, dtype=torch.float32)
    graph = SparseTensor(row=row, col=col, value=values, sparse_sizes=coo.shape)
    matrix = torch.sparse_coo_tensor(torch.stack((row, col)), values, coo.shape)

    model = ARAE(x.shape[1], hidden1, hidden2, latent, n_clusters, threshold).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    with torch.no_grad():
        initial = model(x, graph, matrix)[2]
        centers = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit(
            initial.cpu().numpy()).cluster_centers_
        model.cluster_layer.copy_(torch.as_tensor(centers, device=device))
    del initial
    for epoch in range(epochs):
        if epoch % update_interval == 0:
            with torch.no_grad():
                target = target_distribution(model(x, graph, matrix)[1])
        reconstruction, q, _, sew = model(x, graph, matrix)
        expression_loss = F.mse_loss(reconstruction, x)
        sew_loss = F.mse_loss(sew, x)
        kl_loss = F.kl_div(q.log(), target, reduction="batchmean")
        loss = expression_weight * expression_loss + sew_weight * sew_loss + kl_weight * kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(x, graph, matrix)[2].cpu().numpy()


def mclust(embedding, n_clusters, seed=2020):
    from rpy2 import robjects as ro
    from rpy2.robjects import numpy2ri

    embedding = np.asarray(embedding)
    if embedding.ndim != 2 or not np.isfinite(embedding).all():
        raise ValueError("Expected a finite spot-by-feature embedding")
    np.random.seed(seed)
    ro.r.library("mclust")
    ro.r["set.seed"](seed)
    convert = numpy2ri.converter.py2rpy
    fit = ro.r["Mclust"](convert(embedding), int(n_clusters), "EEE")
    if fit is ro.NULL or fit.names is ro.NULL or "classification" not in list(fit.names):
        raise RuntimeError("mclust EEE returned no classification")
    labels = np.asarray(fit.rx2("classification"), dtype=int)
    if labels.shape != (len(embedding),) or not np.all((labels >= 1) & (labels <= n_clusters)):
        raise RuntimeError("mclust EEE returned invalid spot labels")
    return labels


def plot_domains(coordinates, domains, output_dir):
    x, y = coordinates[:, 0], -coordinates[:, 1]
    levels = np.unique(domains)
    colors = (plt.get_cmap("tab10").colors if len(levels) <= 10
              else plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(levels))))
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for index, level in enumerate(levels):
        in_domain = domains == level
        ax.scatter(x[in_domain], y[in_domain], s=1.2, color=colors[index],
                   linewidths=0, label=str(level), rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(title="Domain", bbox_to_anchor=(1, 0.5), loc="center left",
              frameon=False, markerscale=4)
    fig.savefig(output_dir / "domains.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    cols = min(5, len(levels))
    rows = (len(levels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.75 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for index, (ax, level) in enumerate(zip(axes.flat, levels)):
        in_domain = domains == level
        ax.scatter(x, y, s=0.55, color="#dedede", linewidths=0, rasterized=True)
        ax.scatter(x[in_domain], y[in_domain], s=0.8, color=colors[index],
                   linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(f"Domain {level}")
    fig.tight_layout()
    fig.savefig(output_dir / "domains_by_cluster.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
