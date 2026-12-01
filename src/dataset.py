from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

if TYPE_CHECKING:
    from .batch import AffinityBatch


ROOT = Path(__file__).resolve().parents[1]
SMILES_COLUMN = "compound_smiles"
PROTEIN_COLUMN = "protein_id"
LABEL_COLUMN = "affinity"


class FeatureTables(TypedDict):
    unimol: dict[str, Tensor]
    esm2: dict[str, Tensor]
    mol_graph: dict[str, Data]
    protein_graph: dict[str, Data]


class AffinitySample(TypedDict):
    unimol: Tensor
    esm2: Tensor
    mol_graph: Data
    protein_graph: Data
    y: Tensor


def load_graphs(path: Path) -> dict[str, Data]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload.get("graphs", payload)


def load_features(feature_dir: Path) -> FeatureTables:
    return {
        "unimol": torch.load(
            feature_dir / "drug_embeddings.pt",
            map_location="cpu",
            weights_only=True,
        ),
        "esm2": torch.load(
            feature_dir / "protein_embeddings.pt",
            map_location="cpu",
            weights_only=True,
        ),
        "mol_graph": load_graphs(feature_dir / "drug_graphs.pt"),
        "protein_graph": load_graphs(feature_dir / "protein_graphs.pt"),
    }


class DTADataset(Dataset[AffinitySample]):
    def __init__(self, csv_path: Path, features: FeatureTables) -> None:
        frame = pd.read_csv(
            csv_path,
            usecols=[SMILES_COLUMN, PROTEIN_COLUMN, LABEL_COLUMN],
            dtype={SMILES_COLUMN: str, PROTEIN_COLUMN: str},
            keep_default_na=False,
            skip_blank_lines=False,
        )
        self.smiles: list[str] = frame[SMILES_COLUMN].str.strip().tolist()
        self.protein_ids: list[str] = frame[PROTEIN_COLUMN].str.strip().tolist()
        self.labels = torch.tensor(
            pd.to_numeric(frame[LABEL_COLUMN]).to_numpy(), dtype=torch.float32
        )
        self.features = features

        if frame.empty or "" in self.smiles or "" in self.protein_ids:
            raise ValueError(f"{csv_path.name}: empty table, SMILES, or protein ID")
        if not torch.isfinite(self.labels).all():
            raise ValueError(f"{csv_path.name}: affinity values must be finite")

        drug_keys = set(self.smiles)
        protein_keys = set(self.protein_ids)
        missing_keys = {
            "drug_embeddings.pt": drug_keys.difference(features["unimol"]),
            "drug_graphs.pt": drug_keys.difference(features["mol_graph"]),
            "protein_embeddings.pt": protein_keys.difference(features["esm2"]),
            "protein_graphs.pt": protein_keys.difference(features["protein_graph"]),
        }
        for filename, missing in missing_keys.items():
            if missing:
                examples = ", ".join(sorted(missing)[:3])
                raise KeyError(
                    f"{csv_path.name}: {filename} is missing {len(missing)} "
                    f"required keys, including {examples}"
                )

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, index: int) -> AffinitySample:
        smiles = self.smiles[index]
        protein_id = self.protein_ids[index]
        return {
            "unimol": self.features["unimol"][smiles].float(),
            "esm2": self.features["esm2"][protein_id].float(),
            "mol_graph": self.features["mol_graph"][smiles],
            "protein_graph": self.features["protein_graph"][protein_id],
            "y": self.labels[index],
        }


def dta_collate_fn(samples: list[AffinitySample]) -> AffinityBatch:
    return {
        "unimol": torch.stack([sample["unimol"] for sample in samples]),
        "esm2": torch.stack([sample["esm2"] for sample in samples]),
        "mol_graph": Batch.from_data_list([sample["mol_graph"] for sample in samples]),
        "protein_graph": Batch.from_data_list([sample["protein_graph"] for sample in samples]),
        "y": torch.stack([sample["y"] for sample in samples]),
    }


def build_dataloaders(
    batch_size: int = 32,
    num_workers: int = 0,
    *,
    dataset: str = "kiba",
) -> tuple[DataLoader, DataLoader]:
    dataset_dir = ROOT / "datasets" / dataset
    features = load_features(dataset_dir / "features")
    train_set = DTADataset(dataset_dir / "train.csv", features)
    test_set = DTADataset(dataset_dir / "test.csv", features)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=dta_collate_fn,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dta_collate_fn,
    )
    return train_loader, test_loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="kiba")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    train_loader, test_loader = build_dataloaders(
        batch_size=args.batch_size, dataset=args.dataset
    )
    for split, loader in (("train", train_loader), ("test", test_loader)):
        batch = next(iter(loader))
        print(f"{split}: {len(loader.dataset)} rows; labels {tuple(batch['y'].shape)}")
        for key in ("unimol", "esm2"):
            print(f"  {key}: {tuple(batch[key].shape)}")
        for key in ("mol_graph", "protein_graph"):
            graph = batch[key]
            print(f"  {key}: x={tuple(graph.x.shape)}, edge_attr={tuple(graph.edge_attr.shape)}")


if __name__ == "__main__":
    main()
