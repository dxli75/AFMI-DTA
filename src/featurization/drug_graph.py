import argparse
import csv
from pathlib import Path

import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures
from torch_geometric.data import Data
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "test")
UNKNOWN = "Unknown"
HYBRIDIZATION = Chem.rdchem.HybridizationType
CHIRAL_TYPE = Chem.rdchem.ChiralType
BOND_TYPE = Chem.rdchem.BondType
BOND_STEREO = Chem.rdchem.BondStereo

ATOM_GROUPS = (
    (
        (
            "B", "Br", "C", "Cl", "F", "H", "I", "N", "Na", "O", "P", "S",
            "Se", "Si", "K", "Ca", "Mg", "Li", "Zn", "Fe", UNKNOWN,
        ),
        Chem.Atom.GetSymbol,
    ),
    ((0, 1, 2, 3, 4, 5, 6, UNKNOWN), Chem.Atom.GetDegree),
    ((0, 1, 2, 3, 4, UNKNOWN), Chem.Atom.GetTotalNumHs),
    ((-2, -1, 0, 1, 2, UNKNOWN), Chem.Atom.GetFormalCharge),
    (
        (
            HYBRIDIZATION.SP,
            HYBRIDIZATION.SP2,
            HYBRIDIZATION.SP3,
            HYBRIDIZATION.SP3D,
            HYBRIDIZATION.SP3D2,
            UNKNOWN,
        ),
        Chem.Atom.GetHybridization,
    ),
    (
        (
            CHIRAL_TYPE.CHI_UNSPECIFIED,
            CHIRAL_TYPE.CHI_TETRAHEDRAL_CW,
            CHIRAL_TYPE.CHI_TETRAHEDRAL_CCW,
            UNKNOWN,
        ),
        Chem.Atom.GetChiralTag,
    ),
)

BOND_GROUPS = (
    (
        (
            BOND_TYPE.SINGLE, BOND_TYPE.DOUBLE, BOND_TYPE.TRIPLE,
            BOND_TYPE.AROMATIC, UNKNOWN,
        ),
        Chem.Bond.GetBondType,
    ),
    (
        (
            BOND_STEREO.STEREONONE, BOND_STEREO.STEREOANY,
            BOND_STEREO.STEREOZ, BOND_STEREO.STEREOE, UNKNOWN,
        ),
        Chem.Bond.GetStereo,
    ),
)

PHARMACOPHORE_FAMILIES = (
    "Donor", "Acceptor", "Hydrophobe", "Aromatic", "PosIonizable",
    "NegIonizable", "Halogen",
)
PHARMACOPHORE_INDEX = {
    family: index for index, family in enumerate(PHARMACOPHORE_FAMILIES)
}
FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
)
NODE_DIM = (
    sum(len(choices) for choices, _ in ATOM_GROUPS)
    + 3
    + len(PHARMACOPHORE_FAMILIES)
)
EDGE_DIM = sum(len(choices) for choices, _ in BOND_GROUPS) + 3


def load_smiles(dataset_dir: Path) -> list[str]:
    smiles: dict[str, None] = {}

    for split in SPLITS:
        csv_path = dataset_dir / f"{split}.csv"
        with csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "compound_smiles" not in (reader.fieldnames or []):
                raise ValueError(f"{csv_path.name}: missing compound_smiles")

            for row in reader:
                value = (row["compound_smiles"] or "").strip()
                if not value:
                    raise ValueError(f"{csv_path.name}:{reader.line_num}: empty SMILES")
                smiles[value] = None

    if not smiles:
        raise ValueError(f"No SMILES found in {dataset_dir}")
    return list(smiles)


def one_hot(value, choices: tuple) -> list[float]:
    category = value if value in choices else UNKNOWN
    return [float(category == choice) for choice in choices]


def pharmacophore_features(molecule: Chem.Mol) -> list[list[float]]:
    flags = [
        [0.0] * len(PHARMACOPHORE_FAMILIES)
        for _ in range(molecule.GetNumAtoms())
    ]
    for feature in FEATURE_FACTORY.GetFeaturesForMol(molecule):
        index = PHARMACOPHORE_INDEX.get(feature.GetFamily())
        if index is None:
            continue
        for atom_id in feature.GetAtomIds():
            flags[atom_id][index] = 1.0
    return flags


def atom_features(atom: Chem.Atom, pharmacophore: list[float]) -> list[float]:
    features = []
    for choices, getter in ATOM_GROUPS:
        features.extend(one_hot(getter(atom), choices))
    features.extend((
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        atom.GetMass() / 100.0,
    ))
    features.extend(pharmacophore)
    return features


def bond_features(bond: Chem.Bond) -> list[float]:
    features = []
    for choices, getter in BOND_GROUPS:
        features.extend(one_hot(getter(bond), choices))
    features.extend((
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        bond.GetBondTypeAsDouble(),
    ))
    return features


def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty molecule: {smiles!r}")

    flags = pharmacophore_features(molecule)
    nodes = [
        atom_features(atom, flags[atom.GetIdx()]) for atom in molecule.GetAtoms()
    ]
    edges = []
    edge_features = []

    for bond in molecule.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        edges.extend(((start, end), (end, start)))
        edge_features.extend((features, features))

    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2)
    edge_attr = torch.tensor(edge_features, dtype=torch.float32).reshape(-1, EDGE_DIM)
    return Data(
        x=torch.tensor(nodes, dtype=torch.float32),
        edge_index=edge_index.t().contiguous(),
        edge_attr=edge_attr,
        smiles=smiles,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "kiba"), default="davis")
    args = parser.parse_args()

    dataset_dir = ROOT / "datasets" / args.dataset
    smiles_list = load_smiles(dataset_dir)
    graphs = {
        smiles: smiles_to_graph(smiles)
        for smiles in tqdm(smiles_list, desc=f"Drug graphs · {args.dataset}")
    }

    output_path = dataset_dir / "features" / "drug_graphs.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "graphs": graphs,
            "node_dim": NODE_DIM,
            "edge_dim": EDGE_DIM,
            "dataset": args.dataset,
            "invalid_smiles": [],
        },
        output_path,
    )
    print(f"{args.dataset}: {len(graphs)} graphs -> {output_path}")


if __name__ == "__main__":
    main()
