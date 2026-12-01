import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn.conv import GATv2Conv
from torch_geometric.nn.pool import global_add_pool
from torch_geometric.utils import softmax


class Projection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


class GATv2Encoder(nn.Module):
    def __init__(
            self,
            node_dim: int,
            edge_dim: int,
            hidden_dim: int,
            num_layers: int,
            dropout: float,
            heads: int = 4,
    ) -> None:
        super().__init__()
        head_dim = hidden_dim // heads

        self.node_proj = Projection(node_dim, hidden_dim, dropout)
        self.convs = nn.ModuleList(
            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=head_dim,
                heads=heads,
                concat=True,
                dropout=dropout,
                edge_dim=edge_dim,
                add_self_loops=False,
            )
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: Data) -> Tensor:
        node_embeddings = self.node_proj(graph.x.float())
        edge_index = graph.edge_index
        edge_features = graph.edge_attr.float()

        for conv, norm in zip(self.convs, self.norms, strict=True):
            update = conv(node_embeddings, edge_index, edge_features)
            node_embeddings = norm(node_embeddings + self.dropout(update))

        return node_embeddings


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
            self,
            node_embeddings: Tensor,
            graph_indices: Tensor,
    ) -> Tensor:
        logits = self.score(node_embeddings).squeeze(-1)
        weights = softmax(logits, graph_indices)
        weighted_nodes = node_embeddings * weights.unsqueeze(-1)
        return global_add_pool(weighted_nodes, graph_indices)


class GateFuse(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.out = Projection(hidden_dim, hidden_dim, dropout).net

    def forward(
            self,
            global_embedding: Tensor,
            graph_embedding: Tensor,
    ) -> Tensor:
        inputs = torch.cat((global_embedding, graph_embedding), dim=-1)
        weights = self.gate(inputs)
        fused = weights * global_embedding + (1.0 - weights) * graph_embedding
        return self.out(fused)


class LowRankBilinear(nn.Module):
    def __init__(self, hidden_dim: int, rank_dim: int, dropout: float) -> None:
        super().__init__()
        self.drug_proj = nn.Linear(hidden_dim, rank_dim)
        self.protein_proj = nn.Linear(hidden_dim, rank_dim)
        self.out = Projection(rank_dim, hidden_dim, dropout).net

    def forward(
            self,
            drug_embedding: Tensor,
            protein_embedding: Tensor,
    ) -> Tensor:
        drug_factors = self.drug_proj(drug_embedding)
        protein_factors = self.protein_proj(protein_embedding)
        return self.out(drug_factors * protein_factors)


class AffinityHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        expanded_dim = 2 * hidden_dim

        input_proj = Projection(in_dim, expanded_dim, dropout).net
        hidden_proj = Projection(expanded_dim, hidden_dim, dropout).net
        output_layer = nn.Linear(hidden_dim, 1)
        self.net = nn.Sequential(input_proj, hidden_proj, output_layer)

        nn.init.xavier_uniform_(output_layer.weight, gain=0.1)
        nn.init.zeros_(output_layer.bias)

    def forward(self, pair_features: Tensor) -> Tensor:
        return self.net(pair_features).squeeze(-1)
