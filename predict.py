import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.batch import move_batch_to_device
from src.dataset import DTADataset, dta_collate_fn, load_features
from src.metrics import compute_metrics, format_metrics
from src.model import AMFIDTA

ROOT = Path(__file__).resolve().parent
MODEL_KEYS = (
    "unimol_dim",
    "esm2_dim",
    "mol_node_dim",
    "mol_edge_dim",
    "protein_node_dim",
    "protein_edge_dim",
    "hidden_dim",
    "mol_graph_layers",
    "protein_graph_layers",
    "rank_dim",
    "dropout",
    "gat_heads",
)


def load_test_data(csv_path: Path, batch_size: int, num_workers: int):
    features = load_features(csv_path.parent / "features")
    test_set = DTADataset(csv_path, features)
    loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dta_collate_fn,
    )
    return test_set, loader


@torch.inference_mode()
def inference(model, loader, device, label_mean: float, label_std: float):
    model.eval()
    targets = []
    predictions = []

    for batch in tqdm(loader, desc="Inference"):
        batch = move_batch_to_device(batch, device)
        predicted = model(batch).reshape(-1) * label_std + label_mean
        targets.append(batch["y"].reshape(-1).cpu())
        predictions.append(predicted.cpu())

    return torch.cat(targets), torch.cat(predictions)


def save_predictions(
        csv_path: Path,
        output_path: Path,
        test_set: DTADataset,
        targets: torch.Tensor,
        predictions: torch.Tensor,
) -> None:
    frame = pd.read_csv(csv_path, keep_default_na=False, skip_blank_lines=False)
    if (
            len(frame) != len(targets)
            or len(frame) != len(predictions)
            or frame["compound_smiles"].str.strip().tolist() != test_set.smiles
            or frame["protein_id"].str.strip().tolist() != test_set.protein_ids
            or not torch.equal(targets, test_set.labels)
    ):
        raise RuntimeError("Predictions do not match the original test CSV rows")

    frame["y_true"] = targets.double().numpy()
    frame["y_pred"] = predictions.double().numpy()
    frame["error"] = frame["y_pred"] - frame["y_true"]
    frame["abs_error"] = frame["error"].abs()
    frame["squared_error"] = frame["error"] ** 2
    frame.to_csv(output_path, index=False, mode="x")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--weights", choices=("last.pt", "best.pt", "best_mse.pt"), default="last.pt")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config_path = args.run_dir / "config.json"
    weights_path = args.run_dir / args.weights
    suffix = "" if weights_path.stem == "last" else f"_{weights_path.stem}"
    output_path = args.output or args.run_dir / f"test_predictions{suffix}.csv"
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Choose a new --output path: {output_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    if dataset not in ("davis", "kiba"):
        raise ValueError(f"Unsupported dataset in {config_path}: {dataset!r}")
    label_mean, label_std = float(config["label_mean"]), float(config["label_std"])
    if not (math.isfinite(label_mean) and math.isfinite(label_std) and label_std > 0):
        raise ValueError(f"Invalid label normalization in {config_path}")

    batch_size = config["batch_size"] if args.batch_size is None else args.batch_size
    csv_path = ROOT / "datasets" / dataset / "test.csv"
    test_set, loader = load_test_data(csv_path, batch_size, config.get("num_workers", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AMFIDTA(**{key: config[key] for key in MODEL_KEYS})
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    targets, predictions = inference(model, loader, device, label_mean, label_std)
    metrics = compute_metrics(targets, predictions)
    save_predictions(csv_path, output_path, test_set, targets, predictions)

    print(f"{dataset}: {len(test_set)} test rows | {device} | {weights_path.name}")
    print(format_metrics(metrics))
    print(f"Predictions: {output_path}")


if __name__ == "__main__":
    main()
