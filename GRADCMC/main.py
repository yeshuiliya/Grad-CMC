import argparse
import csv
from pathlib import Path
import random
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data_load import load_dataset
from model import VAE
from trainer import SCMGTrainer

CONFIG_PATH = Path(__file__).resolve().with_name("configs.yaml")
METRICS = ("acc", "nmi", "ari", "fscore", "pur", "precision", "recall", "vmeasure")


def load_config(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_results(output, rows):
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "view", *METRICS))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'View':<10}{'ACC':>13}{'NMI':>13}{'ARI':>13}{'F1':>13}")
    for row in rows:
        values = (row[key] for key in METRICS[:4])
        print(f"{row['view']:<10}" + "".join(f"{value:>13.4f}" for value in values))


def run_dataset_experiment(dataset_name, config, config_dir):
    dataset, n_clusters, view_keys = load_dataset(config_dir / config["data"])
    device_name = config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    use_cuda = device.type == "cuda"

    seed = config["seed"]
    output = config_dir / config["output_dir"] / dataset_name / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    rank = config["R"]
    view_count = len(view_keys)
    print(
        f"{dataset_name} | seed={seed} | device={device} | "
        f"samples={len(dataset)} | views={view_count} | R={rank}"
    )

    setup_seed(seed)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    evaluation_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = VAE(view_num=view_count, use_cuda=use_cuda, **config["network"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    trainer = SCMGTrainer(
        model,
        optimizer,
        rank=rank,
        use_cuda=use_cuda,
        view_num=view_count,
        alpha=config["alpha"],
        beta=config["beta"],
    )
    results = trainer.train(train_loader, evaluation_loader, epochs, n_clusters)
    torch.save(model.state_dict(), output / f"{dataset_name}_seed{seed}.pt")
    rows = [
        {"seed": seed, "view": key, **results[view]}
        for view, key in enumerate(view_keys)
    ]
    write_results(output, rows)


def main():
    parser = argparse.ArgumentParser(description="Train Grad-CMC on PatchedMNIST.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--seed", type=int, help="override the configured seed")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    path = args.config.resolve()
    config = load_config(path)
    for dataset_name, settings in config["datasets"].items():
        experiment = {**config["defaults"], **settings}
        if args.seed is not None:
            experiment["seed"] = args.seed
        run_dataset_experiment(dataset_name, experiment, path.parent)


if __name__ == "__main__":
    main()
