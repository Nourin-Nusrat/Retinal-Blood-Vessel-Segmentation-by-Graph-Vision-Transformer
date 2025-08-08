import torch
import torch.nn as nn
import torch.nn.functional as F 
from torch_geometric.nn import GATConv

class GNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, heads=4, num_layers=4):
        super().__init__()
        out_channels = out_channels or in_channels
        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.norm_layers = nn.ModuleList()

        # First layer can change channel size
        self.gat_layers.append(GATConv(in_channels, out_channels // heads, heads=heads, concat=True))
        self.norm_layers.append(nn.LayerNorm(out_channels))

        # Additional layers keep channels fixed
        for _ in range(num_layers - 1):
            self.gat_layers.append(GATConv(out_channels, out_channels // heads, heads=heads, concat=True))
            self.norm_layers.append(nn.LayerNorm(out_channels))

    def forward(self, x, edge_index):
        for i in range(self.num_layers):
            residual = x
            x = self.gat_layers[i](x, edge_index)
            x = self.norm_layers[i](x)
            x = F.elu(x)
            x = x + residual  # Residual connection
        return x
    


