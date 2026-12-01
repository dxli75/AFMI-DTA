import torch
from torch import Tensor, nn

from .batch import AffinityBatch
from .layers import (
    AffinityHead,
    AttentionPool,
    GateFuse,
    GATv2Encoder,
    LowRankBilinear,
    Projection,
)


class AMFIDTA(nn.Module):
    def __init__(
        self,
        unimol_dim: int,
        esm2_dim: int,
        mol_node_dim: int,
        mol_edge_dim: int,
        protein_node_dim: int,
        protein_edge_dim: int,
        hidden_dim: int,
        mol_graph_layers: int,
        protein_graph_layers: int,
        rank_dim: int,
        dropout: float,
        gat_heads: int = 4,
    ) -> None:
        super().__init__()

        self.unimol_proj = Projection(unimol_dim, hidden_dim, dropout)
        self.drug_encoder = GATv2Encoder(
            node_dim=mol_node_dim,
            edge_dim=mol_edge_dim,
            hidden_dim=hidden_dim,
            num_layers=mol_graph_layers,
            dropout=dropout,
            heads=gat_heads,
        )
        self.drug_pool = AttentionPool(hidden_dim, dropout)
        self.drug_fusion = GateFuse(hidden_dim, dropout)

        self.esm2_proj = Projection(esm2_dim, hidden_dim, dropout)
        self.protein_encoder = GATv2Encoder(
            node_dim=protein_node_dim,
            edge_dim=protein_edge_dim,
            hidden_dim=hidden_dim,
            num_layers=protein_graph_layers,
            dropout=dropout,
            heads=gat_heads,
        )
        self.protein_pool = AttentionPool(hidden_dim, dropout)
        self.protein_fusion = GateFuse(hidden_dim, dropout)

        self.interaction = LowRankBilinear(hidden_dim, rank_dim, dropout)
        self.head = AffinityHead(5 * hidden_dim, hidden_dim, dropout)

    def encode_drug(self, batch: AffinityBatch) -> Tensor:
        unimol_embedding = self.unimol_proj(batch["unimol"].float())
        molecule_graph = batch["mol_graph"]
        node_embeddings = self.drug_encoder(molecule_graph)
        graph_embedding = self.drug_pool(node_embeddings, molecule_graph.batch)
        return self.drug_fusion(unimol_embedding, graph_embedding)

    def encode_protein(self, batch: AffinityBatch) -> Tensor:
        esm2_embedding = self.esm2_proj(batch["esm2"].float())
        protein_graph = batch["protein_graph"]
        node_embeddings = self.protein_encoder(protein_graph)
        graph_embedding = self.protein_pool(node_embeddings, protein_graph.batch)
        return self.protein_fusion(esm2_embedding, graph_embedding)

    def forward(self, batch: AffinityBatch) -> Tensor:
        drug_embedding = self.encode_drug(batch)
        protein_embedding = self.encode_protein(batch)
        interaction = self.interaction(drug_embedding, protein_embedding)

        pair_features = torch.cat(
            (
                drug_embedding,
                protein_embedding,
                drug_embedding * protein_embedding,
                (drug_embedding - protein_embedding).abs(),
                interaction,
            ),
            dim=-1,
        )
        return self.head(pair_features)


Model = AMFIDTA