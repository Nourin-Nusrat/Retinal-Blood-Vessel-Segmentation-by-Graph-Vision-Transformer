import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.nn import LayerNorm
from torch_geometric.utils import grid

class GNNBlock(nn.Module):
    def __init__(self, in_channels):
        super(GNNBlock, self).__init__()
        self.conv1 = GCNConv(in_channels, in_channels)
        self.norm1 = LayerNorm(in_channels)
        self.conv2 = GCNConv(in_channels, in_channels)
        self.norm2 = LayerNorm(in_channels)

    def forward(self, x, edge_index):
        identity = x
        x = F.relu(self.norm1(self.conv1(x, edge_index)))
        x = self.norm2(self.conv2(x, edge_index))
        return x + identity  # Residual

class GNNBlock(nn.Module):
    def __init__(self, in_channels):
        super(GNNBlock, self).__init__()
        self.gat1 = GATConv(in_channels, in_channels // 4, heads=4)
        self.gat2 = GATConv(in_channels, in_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x

def grid_8_connected(H, W):
    edge_index_4, _ = grid(H, W)
    edge_set = set([tuple(e.tolist()) for e in edge_index_4.t()])

    def add_edge(i1, j1, i2, j2):
        if 0 <= i2 < H and 0 <= j2 < W:
            src = i1 * W + j1
            tgt = i2 * W + j2
            edge_set.add((src, tgt))

    for i in range(H):
        for j in range(W):
            for di, dj in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                add_edge(i, j, i + di, j + dj)

    edge_index = torch.tensor(list(edge_set), dtype=torch.long).t().contiguous()
    return edge_index, None

class GNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, heads=4, num_layers=4):
        super().__init__()
        out_channels = out_channels or in_channels
        self.num_layers = num_layers
        self.heads = heads
        self.out_channels = out_channels

        self.gat_layers = nn.ModuleList()
        self.gnn_layers = nn.ModuleList()
        self.norm1_layers = nn.ModuleList()
        self.norm2_layers = nn.ModuleList()
        self.weights = nn.ParameterList()

        for i in range(num_layers):
            # Pre-norm before attention
            self.norm1_layers.append(nn.LayerNorm(in_channels if i == 0 else out_channels))

            # Graph attention layer
            self.gat_layers.append(GATConv(
                in_channels if i == 0 else out_channels,
                out_channels // heads,
                heads=heads,
                concat=True,
                add_self_loops=True
            ))

            # Weight matrix w_k for equation (7)
            self.weights.append(nn.Parameter(torch.Tensor(out_channels, out_channels)))
            nn.init.xavier_uniform_(self.weights[-1])

            # Pre-norm before GNN
            self.norm2_layers.append(nn.LayerNorm(out_channels))

            # Simple MLP as GNN
            self.gnn_layers.append(nn.Sequential(
                nn.Linear(out_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels)
            ))

    def forward(self, x, edge_index):
        for i in range(self.num_layers):
            # --- Graph Attention ---
            residual1 = x
            x = self.norm1_layers[i](x)
            x = self.gat_layers[i](x, edge_index)  # shape: [N, out_channels]
            x = torch.matmul(x, self.weights[i])  # apply w_k
            x = F.relu(x)
            x = x + residual1  # Residual connection after attention

            # --- GNN Propagation ---
            residual2 = x
            x = self.norm2_layers[i](x)
            x = self.gnn_layers[i](x)
            x = x + residual2  # Residual after GNN
        return x
