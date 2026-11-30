import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import torch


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


def refine_domains(labels, neighbors):
    labels = np.asarray(labels)
    result = []
    for row in neighbors:
        votes = labels[row].tolist()
        result.append(max(votes, key=votes.count))
    return np.asarray(result, dtype=labels.dtype)


def save_results(adata, metrics, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        for label in ("mclust", "refine"):
            fig, ax = plt.subplots(figsize=(8, 8))
            sc.pl.spatial(
                adata,
                color=label,
                ax=ax,
                show=False,
                title=f"{label} (ARI {metrics[label]['ARI']:.3f})",
            )
            fig.savefig(stage / f"{label}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
        adata.write_h5ad(stage / "results.h5ad")
        spots = adata.obs[["ground_truth", "mclust", "refine"]].copy()
        spots.insert(0, "y", adata.obsm["spatial"][:, 1])
        spots.insert(0, "x", adata.obsm["spatial"][:, 0])
        spots.to_csv(stage / "predictions.csv", index_label="barcode")
        (stage / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        for output in stage.iterdir():
            output.replace(destination / output.name)
