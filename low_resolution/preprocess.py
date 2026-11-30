from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def load_section(data_dir, deconvolution):
    data_dir = Path(data_dir)
    adata = sc.read_visium(
        data_dir, count_file="filtered_feature_bc_matrix.h5", load_images=True
    )
    adata.var_names_make_unique()

    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)

    metadata = pd.read_csv(data_dir / "metadata.tsv", sep="\t", dtype={"barcode": str})
    if "barcode" in metadata:
        metadata = metadata.set_index("barcode", verify_integrity=True)
    if not metadata.index.is_unique or "layer_guess" not in metadata:
        raise ValueError("DLPFC metadata must contain unique barcodes and layer_guess.")
    labels = metadata["layer_guess"].reindex(adata.obs_names)
    proportions = pd.read_csv(deconvolution, sep="\t", index_col=0)
    if not proportions.index.is_unique or proportions.shape[1] == 0:
        raise ValueError("The deconvolution table needs unique barcodes and cell-type columns.")
    barcodes = proportions.index.intersection(labels.dropna().index, sort=False)
    if len(barcodes) == 0:
        raise ValueError("Expression, anatomical labels and proportions share no spots.")
    proportions = proportions.loc[barcodes]
    if not np.isfinite(proportions.to_numpy(dtype=float)).all():
        raise ValueError("The aligned deconvolution table contains non-finite values.")

    adata = adata[barcodes].copy()
    adata.obs["ground_truth"] = pd.Categorical(labels.loc[barcodes])
    adata.obsm["res_dec"] = proportions
    adata.var_names = adata.var_names.str.upper()
    expression = adata[:, adata.var["highly_variable"]].X
    if sparse.issparse(expression):
        expression = expression.toarray()
    return adata, np.asarray(expression, dtype=np.float32)


def spatial_neighbors(coordinates, n_neighbors=50):
    xy = np.asarray(coordinates, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Visium coordinates must be a finite, two-column array.")
    if not 0 < n_neighbors < len(xy):
        raise ValueError(f"At least {n_neighbors + 1} aligned spots are required.")
    squares = np.einsum("ij,ij->i", xy, xy)
    distances = xy @ xy.T
    distances *= -2
    distances += squares[:, None]
    distances += squares[None, :]
    np.maximum(distances, 0, out=distances)
    np.fill_diagonal(distances, 0)
    np.sqrt(distances, out=distances)
    return np.stack([row.argsort()[1 : n_neighbors + 1] for row in distances])


def normalized_graph(neighbors, k=3):
    n, available = neighbors.shape
    if not 0 < k <= available:
        raise ValueError("k exceeds the number of available spatial neighbors.")
    rows = np.repeat(np.arange(n), k)
    cols = neighbors[:, :k].reshape(-1)
    graph = sparse.csr_matrix((np.ones(n * k), (rows, cols)), shape=(n, n))
    graph = graph.maximum(graph.T)
    degrees = np.asarray(graph.sum(axis=1)).ravel()
    normalization = sparse.diags(degrees ** -0.5)
    return (normalization @ graph @ normalization + sparse.eye(n)).tocsr()
