import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor
from unimol_tools import UniMolRepr

ROOT = Path(__file__).resolve().parents[2]
SMILES_COLUMN = "compound_smiles"
SPLITS = ("train", "test")


def load_smiles(csv_path: Path) -> list[str]:
    frame = pd.read_csv(
        csv_path,
        usecols=[SMILES_COLUMN],
        dtype={SMILES_COLUMN: str},
        keep_default_na=False,
        skip_blank_lines=False,
    )
    smiles = frame[SMILES_COLUMN].str.strip()
    if smiles.empty:
        raise ValueError(f"{csv_path.name} has no data rows")

    empty_rows = smiles.index[smiles.eq("")].tolist()
    if empty_rows:
        row_number = empty_rows[0] + 1
        raise ValueError(
            f"{csv_path.name} has an empty SMILES at data row {row_number}"
        )
    return smiles.tolist()


@torch.no_grad()
def encode_smiles(model: UniMolRepr, smiles: list[str]) -> Tensor:
    embeddings = model.get_repr(
        smiles,
        return_atomic_reprs=False,
        return_tensor=True,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(smiles):
        raise RuntimeError(
            f"Expected one embedding per SMILES ({len(smiles)} inputs), "
            f"got shape {tuple(embeddings.shape)}"
        )
    return embeddings.cpu().float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="davis")
    args = parser.parse_args()

    dataset_dir = ROOT / "datasets" / args.dataset
    smiles = list(dict.fromkeys(
        smiles
        for split in SPLITS
        for smiles in load_smiles(dataset_dir / f"{split}.csv")
    ))

    model = UniMolRepr(
        data_type="molecule",
        model_name="unimolv2",
        model_size="570m",
        batch_size=8,
        remove_hs=False,
        use_cuda=torch.cuda.is_available(),
    )
    embeddings = encode_smiles(model, smiles)

    output_path = dataset_dir / "features" / "drug_embeddings.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(zip(smiles, embeddings, strict=True)), output_path)
    print(f"{args.dataset}: {tuple(embeddings.shape)} -> {output_path}")


if __name__ == "__main__":
    main()
