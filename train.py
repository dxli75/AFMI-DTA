import argparse
import copy
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.batch import move_batch_to_device
from src.dataset import build_dataloaders
from src.metrics import METRICS, compute_metrics, format_metrics
from src.model import AMFIDTA

ROOT = Path(__file__).resolve().parent
CONFIG = {
    "seed": 42,
    "epochs": 120,
    "lr": 8e-5,
    "eta_min": 1e-6,
    "warmup_epochs": 12,
    "stable_epochs": 12,
    "weight_decay": 8e-5,
    "grad_clip": 1.0,
    "ema_decay": 0.999,
    "rank_weight": 0.05,
    "rank_margin_y": 0.15,
    "rank_tau": 0.5,
    "score_mse_weight": 0.3,
}
MODEL_CONFIG = {
    "hidden_dim": 512,
    "mol_graph_layers": 4,
    "protein_graph_layers": 4,
    "rank_dim": 256,
    "dropout": 0.05,
    "gat_heads": 4,
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def learning_rate(epoch: int, epochs: int) -> float:
    warmup = CONFIG["warmup_epochs"]
    if epoch <= warmup:
        return CONFIG["lr"] * epoch / warmup

    stable_end = warmup + CONFIG["stable_epochs"]
    if epoch <= stable_end:
        return CONFIG["lr"]

    progress = (epoch - stable_end) / max(1, epochs - stable_end)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return CONFIG["eta_min"] + (CONFIG["lr"] - CONFIG["eta_min"]) * cosine


class EMA:
    def __init__(self, model: AMFIDTA, decay: float) -> None:
        self.net = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: AMFIDTA) -> None:
        source = model.state_dict()
        for name, value in self.net.state_dict().items():
            if value.is_floating_point():
                value.mul_(self.decay).add_(source[name], alpha=1.0 - self.decay)
            else:
                value.copy_(source[name])


def build_optimizer(model: AMFIDTA) -> torch.optim.AdamW:
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay
            group.append(parameter)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": CONFIG["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=CONFIG["lr"],
    )


def ranking_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    left, right = torch.triu_indices(
        target.numel(), target.numel(), offset=1, device=target.device
    )
    target_diff = target[left] - target[right]
    selected = target_diff.abs() >= CONFIG["rank_margin_y"]
    if not selected.any():
        return prediction.new_zeros(())

    prediction_diff = prediction[left[selected]] - prediction[right[selected]]
    signed_diff = target_diff[selected].sign() * prediction_diff
    tau = CONFIG["rank_tau"]
    return tau * F.softplus(-signed_diff / tau).mean()


def train_epoch(model, loader, device, label_mean, label_std, optimizer, ema):
    model.train()
    total_loss = total_mse = total_rank = 0.0
    samples = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        batch = move_batch_to_device(batch, device)
        target = batch["y"].float().reshape(-1)
        prediction = model(batch).reshape(-1)
        mse_loss = F.mse_loss(prediction, (target - label_mean) / label_std)
        rank_loss = ranking_loss(prediction, target)
        loss = mse_loss + CONFIG["rank_weight"] * rank_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        optimizer.step()
        ema.update(model)

        count = target.numel()
        samples += count
        total_loss += loss.item() * count
        total_mse += mse_loss.item() * count
        total_rank += rank_loss.item() * count

    return total_loss / samples, total_mse / samples, total_rank / samples


@torch.inference_mode()
def evaluate(model, loader, device, label_mean, label_std):
    model.eval()
    targets = []
    predictions = []
    for batch in tqdm(loader, desc="Eval", leave=False):
        batch = move_batch_to_device(batch, device)
        targets.append(batch["y"].reshape(-1).cpu())
        prediction = model(batch).reshape(-1) * label_std + label_mean
        predictions.append(prediction.cpu())

    return compute_metrics(torch.cat(targets), torch.cat(predictions))


def infer_dimensions(features) -> dict[str, int]:
    unimol = next(iter(features["unimol"].values()))
    esm2 = next(iter(features["esm2"].values()))
    mol_graph = next(iter(features["mol_graph"].values()))
    protein_graph = next(iter(features["protein_graph"].values()))
    return {
        "unimol_dim": unimol.shape[-1],
        "esm2_dim": esm2.shape[-1],
        "mol_node_dim": mol_graph.x.shape[-1],
        "mol_edge_dim": mol_graph.edge_attr.shape[-1],
        "protein_node_dim": protein_graph.x.shape[-1],
        "protein_edge_dim": protein_graph.edge_attr.shape[-1],
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="davis")
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch size must be positive; num-workers must be nonnegative")

    seed_all(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = build_dataloaders(
        dataset=args.dataset, batch_size=args.batch_size, num_workers=args.num_workers
    )
    train_labels = train_loader.dataset.labels.double()
    label_mean = train_labels.mean().item()
    label_std = train_labels.std(unbiased=False).item()
    if label_std <= 1e-12:
        raise ValueError("Training labels have zero or near-zero standard deviation")

    dimensions = infer_dimensions(train_loader.dataset.features)
    model = AMFIDTA(**dimensions, **MODEL_CONFIG).to(device)
    optimizer = build_optimizer(model)
    ema = EMA(model, CONFIG["ema_decay"])

    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = ROOT / "results" / args.dataset / timestamp
    run_dir.mkdir(parents=True)
    write_json(
        run_dir / "config.json",
        {
            **CONFIG,
            **MODEL_CONFIG,
            **dimensions,
            **vars(args),
            "label_mean": label_mean,
            "label_std": label_std,
        },
    )

    best_score = -math.inf
    best_mse = math.inf
    header = ["epoch", "lr", "score", "train_loss", "train_mse_loss", "train_rank_loss"]
    header.extend(f"test_{metric}" for metric in METRICS)
    print(f"{args.dataset}: {len(train_loader.dataset)} train, {len(test_loader.dataset)} test")
    print(f"Device: {device} | Output: {run_dir}")

    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for epoch in range(1, args.epochs + 1):
            lr = learning_rate(epoch, args.epochs)
            for group in optimizer.param_groups:
                group["lr"] = lr

            losses = train_epoch(
                model, train_loader, device, label_mean, label_std, optimizer, ema
            )
            metrics = evaluate(ema.net, test_loader, device, label_mean, label_std)
            score = metrics["CI"] - CONFIG["score_mse_weight"] * metrics["MSE"]
            writer.writerow([epoch, lr, score, *losses, *(metrics[m] for m in METRICS)])
            file.flush()

            torch.save(ema.net.state_dict(), run_dir / "last.pt")
            if score > best_score:
                best_score = score
                torch.save(ema.net.state_dict(), run_dir / "best.pt")
                write_json(run_dir / "best.json", {"epoch": epoch, "score": score, "metrics": metrics})
            if metrics["MSE"] < best_mse:
                best_mse = metrics["MSE"]
                torch.save(ema.net.state_dict(), run_dir / "best_mse.pt")
                write_json(run_dir / "best_mse.json", {"epoch": epoch, "metrics": metrics})

            print(
                f"Epoch {epoch:03d}/{args.epochs} | lr={lr:.2e} | "
                f"train_loss={losses[0]:.5f} | {format_metrics(metrics)}"
            )


if __name__ == "__main__":
    main()
