from typing import TypedDict

import torch
from torch import Tensor
from torch_geometric.data import Batch


class _AffinityInputs(TypedDict):
    unimol: Tensor
    esm2: Tensor
    mol_graph: Batch
    protein_graph: Batch


class AffinityBatch(_AffinityInputs, total=False):
    y: Tensor


def move_batch_to_device(
        batch: AffinityBatch,
        device: torch.device | str,
) -> AffinityBatch:
    batch["unimol"] = batch["unimol"].to(device)
    batch["esm2"] = batch["esm2"].to(device)

    if "y" in batch:
        batch["y"] = batch["y"].to(device)

    batch["mol_graph"] = batch["mol_graph"].to(device)
    batch["protein_graph"] = batch["protein_graph"].to(device)

    return batch
