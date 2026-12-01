import argparse
import csv
from pathlib import Path

import torch
from torch import Tensor
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel, PreTrainedTokenizerBase

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "pretrained" / "esm2_t36_3B_UR50D"
SPLITS = ("train", "test")
MAX_RESIDUES = 1022


def load_proteins(dataset_dir: Path) -> dict[str, str]:
    proteins: dict[str, str] = {}

    for split in SPLITS:
        csv_path = dataset_dir / f"{split}.csv"

        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                protein_id = row["protein_id"].strip()
                sequence = row["protein_sequence"].strip()

                if not protein_id or not sequence:
                    raise ValueError(
                        f"{csv_path.name}:{reader.line_num}: "
                        "empty protein_id or protein_sequence"
                    )

                if proteins.setdefault(protein_id, sequence) != sequence:
                    raise ValueError(
                        f"{csv_path.name}:{reader.line_num}: "
                        f"conflicting sequences for {protein_id}"
                    )

    if not proteins:
        raise ValueError(f"No protein sequences found in {dataset_dir}")

    return proteins


def load_model(
        device: torch.device,
) -> tuple[PreTrainedTokenizerBase, EsmModel]:
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )
    model = EsmModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        add_pooling_layer=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    return tokenizer, model


@torch.inference_mode()
def encode_sequence(
        sequence: str,
        tokenizer: PreTrainedTokenizerBase,
        model: EsmModel,
        device: torch.device,
) -> Tensor:
    pooled = torch.zeros(
        model.config.hidden_size,
        dtype=torch.float32,
        device=device,
    )

    for start in range(0, len(sequence), MAX_RESIDUES):
        chunk = sequence[start: start + MAX_RESIDUES]
        inputs = tokenizer(chunk, return_tensors="pt").to(device)

        hidden = model(**inputs, return_dict=True).last_hidden_state
        residues = hidden[0, 1:-1]

        if residues.shape[0] != len(chunk):
            raise RuntimeError(
                f"Expected {len(chunk)} residue vectors at offset {start}, "
                f"got {residues.shape[0]}"
            )

        pooled += residues.sum(dim=0, dtype=torch.float32)

    return (pooled / len(sequence)).cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="davis")
    args = parser.parse_args()

    dataset_dir = ROOT / "datasets" / args.dataset
    proteins = load_proteins(dataset_dir)
    representatives: dict[str, str] = {}

    for protein_id, sequence in proteins.items():
        representatives.setdefault(sequence, protein_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(device)

    embeddings_by_sequence: dict[str, Tensor] = {}

    for sequence in tqdm(representatives, desc=f"ESM-2 · {args.dataset}"):
        embedding = encode_sequence(sequence, tokenizer, model, device)

        if not torch.isfinite(embedding).all():
            protein_id = representatives[sequence]
            raise RuntimeError(f"Non-finite embedding for {protein_id}")

        embeddings_by_sequence[sequence] = embedding

    features = {
        protein_id: embeddings_by_sequence[sequence]
        for protein_id, sequence in proteins.items()
    }

    output_path = dataset_dir / "features" / "protein_embeddings.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, output_path)

    print(f"Encoded {len(representatives)} unique sequences")
    print(f"Saved {len(features)} protein IDs to {output_path}")


if __name__ == "__main__":
    main()
