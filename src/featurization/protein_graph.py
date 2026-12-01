import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from torch_geometric.data import Data
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "test")

TOP_POCKETS = 3
FALLBACK_TOPK = 20

KNN = 8
RADIUS = 8.0
MAX_KNN_DISTANCE = 15.0

NODE_DIM = 35
EDGE_DIM = 21

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY") + ["X"]

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

DONOR = set("KRHNQSTWY")
ACCEPTOR = set("DENQHSTY")

RBF_CENTERS = torch.linspace(2.0, 22.0, 16)
PARSER = PDBParser(QUIET=True)


def load_protein_ids(dataset_dir: Path) -> list[str]:
    prefix = f"{dataset_dir.name}_"
    protein_ids: set[str] = set()
    for split in SPLITS:
        csv_path = dataset_dir / f"{split}.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "protein_id" not in (reader.fieldnames or []):
                raise ValueError(f"{csv_path.name}: missing protein_id column")
            for row in reader:
                protein_id = (row["protein_id"] or "").strip()
                number = protein_id.removeprefix(prefix)
                if not (protein_id.startswith(prefix) and number.isascii() and number.isdigit()):
                    raise ValueError(f"{csv_path.name}:{reader.line_num}: {protein_id!r}")
                protein_ids.add(protein_id)
    if not protein_ids:
        raise ValueError(f"No protein IDs found in {dataset_dir}")
    return sorted(protein_ids)


def pdb_hash(path: Path) -> bytes:
    return hashlib.sha256(path.read_bytes()).digest()


def resolve_inputs(
    dataset_dir: Path, pocket_dir: Path,
) -> dict[str, tuple[Path, Path]]:
    inputs = {}
    for protein_id in load_protein_ids(dataset_dir):
        pdb_path = dataset_dir / "structures" / f"{protein_id}_af2.pdb"
        pocket_path = pocket_dir / f"{protein_id}_residues.csv"
        for path in (pdb_path, pocket_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        inputs[protein_id] = (pdb_path, pocket_path)
    return inputs


def resolve_legacy_inputs(
    dataset_dir: Path,
    reference_dir: Path,
    pocket_dir: Path,
) -> dict[str, tuple[Path, Path]]:
    protein_ids = load_protein_ids(dataset_dir)
    kiba_references: dict[bytes, list[Path]] = {}
    if dataset_dir.name == "kiba":
        for reference in reference_dir.glob("*.pdb"):
            kiba_references.setdefault(pdb_hash(reference), []).append(reference)

    inputs = {}
    for protein_id in protein_ids:
        pdb_path = dataset_dir / "structures" / f"{protein_id}_af2.pdb"
        fingerprint = pdb_hash(pdb_path)
        if dataset_dir.name == "davis":
            number = int(protein_id.removeprefix("davis_"))
            reference = reference_dir / f"protein{number}.pdb"
            if pdb_hash(reference) != fingerprint:
                raise ValueError(f"{protein_id}: PDB does not match {reference.name}")
        else:
            matches = kiba_references.get(fingerprint, [])
            if len(matches) != 1:
                raise ValueError(
                    f"{protein_id}: expected one reference PDB, found {len(matches)}"
                )
            reference = matches[0]

        pocket_path = pocket_dir / reference.stem / f"{reference.name}_residues.csv"
        if not pocket_path.is_file():
            raise FileNotFoundError(pocket_path)
        inputs[protein_id] = (pdb_path, pocket_path)

    return inputs


def load_pocket_residues(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    for col in ("pocket", "probability", "residue_label"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["residue_label"])
    df["pocket"] = df["pocket"].fillna(0).astype(int)
    df["probability"] = df["probability"].fillna(0.0).clip(0.0, 1.0)
    df["residue_label"] = df["residue_label"].astype(int)

    selected = df[df["pocket"].between(1, TOP_POCKETS)].copy()

    if selected.empty:
        selected = (
            df.sort_values("probability", ascending=False)
            .head(FALLBACK_TOPK)
            .copy()
        )
        selected["pocket"] = 0

    if selected.empty:
        raise RuntimeError(f"{path}: no residues")

    max_prob = selected.groupby("pocket")["probability"].transform("max")
    selected["relative_probability"] = (
            selected["probability"] / (max_prob + 1e-8)
    ).clip(0.0, 1.0)

    return selected


def parse_pdb(path):
    structure = PARSER.get_structure("protein", path)
    residues = []

    for chain in structure[0]:
        for residue in chain:
            if "CA" not in residue:
                continue

            ca = residue["CA"]

            residues.append({
                "chain": str(chain.id),
                "res_id": int(residue.id[1]),
                "aa": AA3.get(residue.resname, "X"),
                "pos": ca.coord.astype(np.float32),
                "bfactor": float(ca.bfactor),
            })

    return residues


def node_feature(item, centroid, density):
    residue = item["residue"]
    aa = residue["aa"]
    pocket = item["pocket"]

    aa_feat = [float(aa == x) for x in AA_LIST]

    chem = [
        HYDRO.get(aa, 0.0) / 5.0,
        1.0 if aa in "KR" else -1.0 if aa in "DE" else 0.0,
        float(aa in "NQSTY"),
        float(aa in "FWYH"),
        float(aa in DONOR),
        float(aa in ACCEPTOR),
        VOLUME.get(aa, 0.0) / 230.0,
    ]

    confidence = float(np.clip(residue["bfactor"] / 100.0, 0.0, 1.0))

    if pocket > 0:
        rank_prior = 1.0 / pocket
        membership = 1.0
        center_dist = min(
            float(np.linalg.norm(residue["pos"] - centroid)) / 20.0,
            1.0,
        )
    else:
        rank_prior = 0.0
        membership = 0.0
        center_dist = 0.0

    feat = aa_feat + chem + [
        confidence,
        item["probability"],
        item["relative_probability"],
        rank_prior,
        membership,
        center_dist,
        density,
    ]

    assert len(feat) == NODE_DIM
    return feat


def edge_feature(distance, seq_dist, radius, sequence, knn):
    rbf = torch.exp(
        -((float(distance) - RBF_CENTERS) ** 2) / 10.0
    ).tolist()

    feat = rbf + [
        float(distance) / 20.0,
        min(float(seq_dist) / 50.0, 1.0),
        float(radius),
        float(sequence),
        float(knn),
    ]

    assert len(feat) == EDGE_DIM
    return feat


def build_edges(residues):
    n = len(residues)

    if n <= 1:
        return [], []

    coords = np.asarray([r["pos"] for r in residues], dtype=np.float32)
    dist = np.linalg.norm(
        coords[:, None, :] - coords[None, :, :],
        axis=-1,
    )

    edges = {}

    def add(i, j, radius=0, sequence=0, knn=0):
        if i == j:
            return

        a, b = sorted((i, j))
        key = (a, b)

        if key not in edges:
            seq_dist = (
                abs(residues[a]["res_id"] - residues[b]["res_id"])
                if residues[a]["chain"] == residues[b]["chain"]
                else 50
            )

            edges[key] = {
                "seq_dist": seq_dist,
                "radius": 0,
                "sequence": 0,
                "knn": 0,
            }

        edges[key]["radius"] |= radius
        edges[key]["sequence"] |= sequence
        edges[key]["knn"] |= knn

    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] <= RADIUS:
                add(i, j, radius=1)

    residue_map = {
        (r["chain"], r["res_id"]): i
        for i, r in enumerate(residues)
    }

    for i, residue in enumerate(residues):
        for rid in (residue["res_id"] - 1, residue["res_id"] + 1):
            j = residue_map.get((residue["chain"], rid))
            if j is not None:
                add(i, j, sequence=1)

    for i in range(n):
        count = 0

        for j in np.argsort(dist[i])[1:]:
            j = int(j)

            if dist[i, j] > MAX_KNN_DISTANCE:
                break

            add(i, j, knn=1)
            count += 1

            if count >= KNN:
                break

    edge_index = []
    edge_attr = []

    for (i, j), info in edges.items():
        feat = edge_feature(
            dist[i, j],
            info["seq_dist"],
            info["radius"],
            info["sequence"],
            info["knn"],
        )

        edge_index.extend(((i, j), (j, i)))
        edge_attr.extend((feat, feat))

    return edge_index, edge_attr


def build_graph(pdb_path: Path, pocket_path: Path) -> Data:
    pocket_df = load_pocket_residues(pocket_path)
    pdb_residues = parse_pdb(pdb_path)

    pocket_map = {
        (str(row["chain"]).strip(), int(row["residue_label"])): {
            "pocket": int(row["pocket"]),
            "probability": float(row["probability"]),
            "relative_probability": float(row["relative_probability"]),
        }
        for _, row in pocket_df.iterrows()
    }

    items = []

    for residue in pdb_residues:
        info = pocket_map.get((residue["chain"], residue["res_id"]))

        if info is not None:
            items.append({
                "residue": residue,
                **info,
            })

    if not items:
        raise RuntimeError(f"{pdb_path.name}: no matched pocket residues")

    coords = np.asarray(
        [item["residue"]["pos"] for item in items],
        dtype=np.float32,
    )

    dist = np.linalg.norm(
        coords[:, None, :] - coords[None, :, :],
        axis=-1,
    )

    densities = np.clip(
        ((dist <= RADIUS).sum(axis=1) - 1) / 20.0,
        0.0,
        1.0,
    )

    centroids = {}

    for pocket in range(1, TOP_POCKETS + 1):
        positions = [
            item["residue"]["pos"]
            for item in items
            if item["pocket"] == pocket
        ]

        if positions:
            centroids[pocket] = np.mean(positions, axis=0)

    nodes = [
        node_feature(
            item,
            centroids.get(item["pocket"], item["residue"]["pos"]),
            float(densities[i]),
        )
        for i, item in enumerate(items)
    ]

    residues = [item["residue"] for item in items]
    edge_index, edge_attr = build_edges(residues)

    x = torch.tensor(nodes, dtype=torch.float32)

    if edge_index:
        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long,
        ).t().contiguous()

        edge_attr = torch.tensor(
            edge_attr,
            dtype=torch.float32,
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="davis")
    parser.add_argument(
        "--reference-structures", type=Path, help="Original PDBs for legacy pocket tables"
    )
    parser.add_argument(
        "--pocket-dir", type=Path, help="Pocket CSV directory (default: the dataset's p2rank directory)"
    )
    args = parser.parse_args()

    dataset_dir = ROOT / "datasets" / args.dataset
    if args.reference_structures is None:
        inputs = resolve_inputs(dataset_dir, args.pocket_dir or dataset_dir / "p2rank")
    else:
        if args.pocket_dir is None:
            parser.error("--reference-structures requires --pocket-dir for legacy inputs")
        inputs = resolve_legacy_inputs(dataset_dir, args.reference_structures, args.pocket_dir)
    graphs = {}
    for protein_id, (pdb_path, pocket_path) in tqdm(
        inputs.items(), desc=f"Protein graphs ({args.dataset})"
    ):
        graphs[protein_id] = build_graph(pdb_path, pocket_path)

    output_path = dataset_dir / "features" / "protein_graphs.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, output_path)
    print(f"{len(graphs)} graphs (node_dim={NODE_DIM}, edge_dim={EDGE_DIM})")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
