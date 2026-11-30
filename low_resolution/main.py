import argparse
from configparser import ConfigParser
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))
    __package__ = "low_resolution"


def read_options():
    parser = argparse.ArgumentParser(description="Run the Visium DLPFC example with expression and cell-type proportions.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/151673.ini")
    parser.add_argument("--data-dir", type=Path, help="Visium directory containing metadata.tsv")
    parser.add_argument("--deconvolution", type=Path, help="Spot-by-cell-type proportions TSV")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--n-clusters", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    config = ConfigParser(interpolation=None)
    with args.config.open(encoding="utf-8") as f:
        config.read_file(f)

    for name in ("data_dir", "deconvolution", "output_dir"):
        if getattr(args, name) is None:
            setattr(args, name, PROJECT_ROOT / config["data"][name])
    model, training = config["model"], config["training"]
    if args.n_clusters is None:
        args.n_clusters = model.getint("n_clusters")
    if args.threshold is None:
        args.threshold = model.getfloat("threshold")
    if args.seed is None:
        args.seed = training.getint("seed")
    if args.epochs is None:
        args.epochs = training.getint("epochs")
    args.hidden1 = model.getint("hidden1")
    args.hidden2 = model.getint("hidden2")
    args.latent = model.getint("latent")
    args.proportion_dropout = model.getfloat("proportion_dropout")
    args.lr = training.getfloat("lr")
    args.weight_decay = training.getfloat("weight_decay")
    args.update_interval = training.getint("update_interval")
    return args


def main():
    args = read_options()
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from .models import train_embedding
    from .preprocess import load_section, normalized_graph, spatial_neighbors
    from .utils import mclust, refine_domains, save_results, set_seed

    set_seed(args.seed)
    adata, expression = load_section(args.data_dir, args.deconvolution)
    neighbors = spatial_neighbors(adata.obsm["spatial"], n_neighbors=50)
    graph = normalized_graph(neighbors, k=3)
    embedding, reconstruction = train_embedding(
        expression,
        graph,
        adata.obsm["res_dec"].to_numpy(dtype=np.float32),
        n_clusters=args.n_clusters,
        threshold=args.threshold,
        device=args.device,
        epochs=args.epochs,
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        latent=args.latent,
        proportion_dropout=args.proportion_dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        update_interval=args.update_interval,
    )
    labels = mclust(embedding, args.n_clusters, seed=2020)
    categories = np.unique(labels)
    adata.obsm["daga"] = embedding
    adata.obsm["z_hat_f"] = reconstruction
    adata.obs["mclust"] = pd.Categorical(labels, categories=categories)
    adata.obs["refine"] = pd.Categorical(refine_domains(labels, neighbors), categories=categories)
    metrics = {}
    for key in ("mclust", "refine"):
        reference, prediction = adata.obs["ground_truth"], adata.obs[key]
        metrics[key] = {
            "ARI": adjusted_rand_score(reference, prediction),
            "NMI": normalized_mutual_info_score(reference, prediction, average_method="arithmetic"),
            "spots": adata.n_obs,
            "clusters": int(prediction.nunique()),
        }
    adata.uns["metrics"] = metrics
    adata.uns["arae"] = {
        "seed": args.seed,
        "epochs": args.epochs,
        "similarity_threshold": args.threshold,
        "n_clusters": args.n_clusters,
        "spatial_neighbors": 3,
        "refinement_neighbors": 50,
        "clustering": "mclust EEE",
        "clustering_seed": 2020,
    }
    save_results(adata, metrics, args.output_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
