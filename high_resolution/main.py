import argparse
import configparser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "high_resolution"


def main():
    parser = argparse.ArgumentParser(description="Train ARAE and plot spatial domains for Slide-seqV2 puck 200127_15.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "Slide-seqV2_MoB.ini")
    parser.add_argument("--data-dir", type=Path, help="Directory containing puck data and used_barcodes.txt")
    parser.add_argument("--output-dir", type=Path, help="Directory for predictions and figures")
    parser.add_argument("--seed", type=int, help="Override the training seed")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device")
    parser.add_argument("--epochs", type=int, help="Override the number of training epochs")
    args = parser.parse_args()

    config = configparser.ConfigParser(interpolation=None)
    with args.config.open(encoding="utf-8") as handle:
        config.read_file(handle)
    model = config["model"]
    training = config["training"]
    data_dir = args.data_dir if args.data_dir is not None else ROOT / config["data"]["data_dir"]
    output_dir = args.output_dir if args.output_dir is not None else ROOT / config["data"]["output_dir"]
    seed = args.seed if args.seed is not None else training.getint("seed")
    epochs = args.epochs if args.epochs is not None else training.getint("epochs")
    if epochs < 1:
        parser.error("epochs must be positive")

    import pandas as pd
    from .preprocess import load_puck, spatial_graph
    from .utils import mclust, plot_domains, set_seed, train_embedding

    set_seed(seed)
    adata = load_puck(data_dir)
    adjacency = spatial_graph(adata.obsm["spatial"], neighbors=12)
    features = adata.X[:, adata.var["highly_variable"].to_numpy()]
    n_clusters = model.getint("n_clusters")
    threshold = model.getfloat("threshold")
    embedding = train_embedding(
        features, adjacency, n_clusters=n_clusters, threshold=threshold, device=args.device,
        epochs=epochs, hidden1=model.getint("hidden1"), hidden2=model.getint("hidden2"),
        latent=model.getint("latent"), lr=training.getfloat("lr"),
        weight_decay=training.getfloat("weight_decay"), loss_weights=(5, 5, 5),
        update_interval=training.getint("update_interval"),
    )
    domains = mclust(embedding, n_clusters, seed=2020)

    adata.obsm["daga"] = embedding
    adata.obsp["spatial_connectivities"] = adjacency
    adata.obs["mclust"] = pd.Categorical(domains)
    adata.uns["arae"] = dict(
        dataset="Slide-seqV2_MoB", training_seed=seed, epochs=epochs, neighbors=12,
        threshold=threshold, n_clusters=n_clusters, mclust_seed=2020,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_dir / "results.h5ad")
    predictions = pd.DataFrame({
        "barcode": adata.obs_names, "xcoord": adata.obsm["spatial"][:, 0],
        "ycoord": adata.obsm["spatial"][:, 1], "mclust": domains,
    })
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    plot_domains(adata.obsm["spatial"], domains, output_dir)


if __name__ == "__main__":
    main()
