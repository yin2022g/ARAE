from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def load_puck(data_dir: Path):
    expression = data_dir / "Puck_200127_15.digital_expression.txt"
    if not expression.exists():
        expression = expression.with_suffix(".txt.gz")
    counts = pd.read_csv(expression, sep="\t", index_col=0)
    locations = pd.read_csv(
        data_dir / "Puck_200127_15_bead_locations.csv",
        usecols=["barcode", "xcoord", "ycoord"],
        dtype={"barcode": str},
    ).set_index("barcode", verify_integrity=True)
    used = pd.read_csv(
        data_dir / "used_barcodes.txt", sep="\t", header=None, dtype=str
    ).iloc[:, 0]
    if used.empty or used.hasnans or not used.is_unique:
        raise ValueError("used_barcodes.txt must contain unique, nonempty barcodes")

    adata = sc.AnnData(counts.T.astype(np.float32, copy=False))
    del counts
    adata.var_names_make_unique()
    adata.obsm["spatial"] = locations.loc[adata.obs_names, ["xcoord", "ycoord"]].to_numpy()
    sc.pp.calculate_qc_metrics(adata, inplace=True)
    adata = adata[used.tolist(), :].copy()
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def spatial_graph(coordinates: np.ndarray, neighbors: int = 12):
    count = len(coordinates)
    if not 1 <= neighbors < count:
        raise ValueError("The number of neighbors must be positive and below the bead count")
    knn = NearestNeighbors(n_neighbors=neighbors + 1).fit(coordinates)
    candidates = knn.kneighbors(coordinates, return_distance=False)
    sources = np.repeat(candidates[:, 0], neighbors)
    destinations = candidates[:, 1:].ravel()
    directed = sparse.csr_matrix(
        (np.ones(len(sources)), (sources, destinations)), shape=(count, count)
    )
    directed.data.fill(1.0)
    undirected = directed.maximum(directed.T)
    degree = np.asarray(undirected.sum(axis=1)).ravel()
    inverse_sqrt = sparse.diags(
        np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    )
    return (inverse_sqrt @ undirected @ inverse_sqrt + sparse.eye(count)).tocsr()
