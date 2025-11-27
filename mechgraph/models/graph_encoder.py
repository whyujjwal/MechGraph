"""
Graph Isomorphism Network (GIN) encoder for molecular graphs.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_mean_pool


class GraphEncoder(nn.Module):
    """
    A Graph Isomorphism Network (GIN) to encode molecular graphs.
    
    Based on the MechGraph paper's encoder module. Uses multiple GIN
    convolution layers followed by global mean pooling to produce
    graph-level embeddings.
    
    Args:
        input_node_dim: Dimension of input node features
        hidden_dim: Hidden dimension for GIN layers
        output_dim: Output embedding dimension
        num_layers: Number of GIN convolution layers (default: 3)
        dropout: Dropout probability (default: 0.0)
    """
    
    def __init__(
        self, 
        input_node_dim: int, 
        hidden_dim: int, 
        output_dim: int, 
        num_layers: int = 3,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Initial layer
        self.convs.append(
            GINConv(
                nn.Sequential(
                    nn.Linear(input_node_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                )
            )
        )
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Subsequent layers
        for _ in range(num_layers - 1):
            self.convs.append(
                GINConv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim)
                    )
                )
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            
        self.final_lin = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the graph encoder.
        
        Args:
            x: Node features [Total_Nodes, Input_Dim]
            edge_index: Connectivity [2, Total_Edges]
            batch_index: Assigns nodes to graphs in the batch [Total_Nodes]
            
        Returns:
            Graph embeddings [Batch_Size, Output_Dim]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = torch.relu(x)
            x = self.dropout(x)
            
        # Global Pooling: Aggregate node features into one vector per graph
        graph_embeddings = global_mean_pool(x, batch_index)
        
        # Final projection
        return self.final_lin(graph_embeddings)
