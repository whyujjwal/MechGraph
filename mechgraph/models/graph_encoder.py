"""
Graph Isomorphism Network (GIN) encoder for molecular graphs with NeuroMatch support.

Implements the order embedding constraint for subgraph matching:
- G_q ⊆ G_t ⟺ ∀i, z_q[i] ≤ z_t[i]
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool
from typing import Optional, Tuple


class GINEncoder(nn.Module):
    """
    Graph Isomorphism Network encoder with support for both:
    1. NeuroMatch (subgraph retrieval with order embeddings)
    2. Graph2Token (keeping node features for cross-attention)
    
    The GIN update rule:
    h_v^{(k)} = MLP^{(k)}((1 + ε^{(k)}) · h_v^{(k-1)} + Σ_{u∈N(v)} h_u^{(k-1)})
    
    For NeuroMatch: z_G = Σ_{v∈G} h_v^{(K)} with non-negative output (ReLU)
    For Graph2Token: Returns node features H ∈ R^{N×d} without pooling
    
    Args:
        input_dim: Dimension of input node features
        hidden_dim: Hidden dimension for GIN layers
        output_dim: Output embedding dimension
        num_layers: Number of GIN convolution layers (default: 5)
        dropout: Dropout probability (default: 0.1)
        eps: Initial epsilon value for GIN (default: 0, learnable)
    """
    
    def __init__(
        self, 
        input_dim: int = 1,
        hidden_dim: int = 256, 
        output_dim: int = 256, 
        num_layers: int = 5,
        dropout: float = 0.1,
        eps: float = 0.0,
        # Backward compatibility aliases
        input_node_dim: int = None,
    ):
        super().__init__()
        
        # Handle backward compatibility
        if input_node_dim is not None:
            input_dim = input_node_dim
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout = nn.Dropout(dropout)
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Initial layer: input_dim -> hidden_dim
        self.convs.append(
            GINConv(
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim)
                ),
                eps=eps,
                train_eps=True  # Learn epsilon
            )
        )
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Subsequent layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 1):
            self.convs.append(
                GINConv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim)
                    ),
                    eps=eps,
                    train_eps=True
                )
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Final projection layer
        self.final_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # For NeuroMatch: ensure non-negative outputs
        self.activation = nn.ReLU()

    def forward(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor,
        return_node_features: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the GIN encoder.
        
        Args:
            x: Node features [Total_Nodes, Input_Dim]
            edge_index: Connectivity [2, Total_Edges]
            batch: Assigns nodes to graphs in the batch [Total_Nodes]
            return_node_features: If True, return node features without pooling (for Graph2Token)
            
        Returns:
            If return_node_features=False: Graph embeddings [Batch_Size, Output_Dim]
            If return_node_features=True: Node features [Total_Nodes, Hidden_Dim]
        """
        # Pass through GIN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = torch.relu(x)
            x = self.dropout(x)
        
        if return_node_features:
            # For Graph2Token: return node features without pooling
            return x
        
        # For NeuroMatch: global sum pooling (order embedding requirement)
        # z_G = Σ_{v∈G} h_v^{(K)}
        graph_embedding = global_add_pool(x, batch)
        
        # Project to output dimension
        graph_embedding = self.final_proj(graph_embedding)
        
        # Apply ReLU to ensure non-negative embeddings (order embedding constraint)
        graph_embedding = self.activation(graph_embedding)
        
        return graph_embedding
    
    def get_node_features(
        self, 
        x: torch.Tensor, 
        edge_index: torch.Tensor, 
        batch: torch.Tensor
    ) -> torch.Tensor:
        """
        Get node-level features for Graph2Token projector.
        
        Args:
            x: Node features [Total_Nodes, Input_Dim]
            edge_index: Connectivity [2, Total_Edges]
            batch: Assigns nodes to graphs [Total_Nodes]
            
        Returns:
            Node features [Total_Nodes, Hidden_Dim]
        """
        return self.forward(x, edge_index, batch, return_node_features=True)


class NeuroMatch(nn.Module):
    """
    NeuroMatch module for subgraph retrieval using order embeddings.
    
    Maps graphs to vectors such that:
    G_q ⊆ G_t ⟺ ∀i, z_q[i] ≤ z_t[i] (coordinate-wise order)
    
    Energy function: E(G_q, G_t) = ||max(0, z_q - z_t)||²
    - E = 0 if G_q is a subgraph of G_t
    - E > 0 otherwise
    
    Args:
        encoder: GINEncoder instance
        margin: Margin for max-margin loss (default: 1.0)
    """
    
    def __init__(self, encoder: GINEncoder, margin: float = 1.0):
        super().__init__()
        self.encoder = encoder
        self.margin = margin
    
    def energy(self, z_q: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Compute order embedding energy.
        
        E(G_q, G_t) = ||max(0, z_q - z_t)||²
        
        Energy is 0 if z_q ≤ z_t element-wise (G_q ⊆ G_t)
        
        Args:
            z_q: Query graph embeddings [B, D]
            z_t: Target graph embeddings [B, D]
            
        Returns:
            Energy values [B]
        """
        # max(0, z_q - z_t) for each dimension
        violation = torch.relu(z_q - z_t)
        # Squared L2 norm
        energy = torch.sum(violation ** 2, dim=-1)
        return energy
    
    def max_margin_loss(
        self, 
        z_query: torch.Tensor, 
        z_positive: torch.Tensor, 
        z_negative: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute max-margin order loss for triplets.
        
        L = Σ max(0, α + E(G_q, G_pos) - E(G_q, G_neg))
        
        We want:
        - E(G_q, G_pos) to be small (query is subgraph of positive)
        - E(G_q, G_neg) to be large (query is NOT subgraph of negative)
        
        Args:
            z_query: Query graph embeddings [B, D]
            z_positive: Positive (supergraph) embeddings [B, D]
            z_negative: Negative graph embeddings [B, D]
            
        Returns:
            Tuple of (loss, E_pos, E_neg)
        """
        E_pos = self.energy(z_query, z_positive)  # Should be 0
        E_neg = self.energy(z_query, z_negative)  # Should be high
        
        # Max-margin loss
        loss = torch.relu(self.margin + E_pos - E_neg)
        return loss.mean(), E_pos, E_neg
    
    def forward(
        self,
        query_batch,
        positive_batch,
        negative_batch
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass computing embeddings and loss for triplets.
        
        Args:
            query_batch: PyG Batch for query (subgraph) graphs
            positive_batch: PyG Batch for positive (supergraph) graphs  
            negative_batch: PyG Batch for negative graphs
            
        Returns:
            Tuple of (loss, z_query, z_positive, z_negative)
        """
        # Encode all graphs
        z_query = self.encoder(
            query_batch.x, query_batch.edge_index, query_batch.batch
        )
        z_positive = self.encoder(
            positive_batch.x, positive_batch.edge_index, positive_batch.batch
        )
        z_negative = self.encoder(
            negative_batch.x, negative_batch.edge_index, negative_batch.batch
        )
        
        # Compute loss
        loss = self.max_margin_loss(z_query, z_positive, z_negative)
        
        return loss, z_query, z_positive, z_negative
    
    def is_subgraph(
        self, 
        z_query: torch.Tensor, 
        z_target: torch.Tensor, 
        threshold: float = 0.1
    ) -> torch.Tensor:
        """
        Check if query graphs are subgraphs of target graphs.
        
        Args:
            z_query: Query embeddings [B, D]
            z_target: Target embeddings [B, D]
            threshold: Energy threshold for subgraph decision
            
        Returns:
            Boolean tensor [B] indicating subgraph relationship
        """
        energy = self.energy(z_query, z_target)
        return energy < threshold
    
    def retrieve(
        self, 
        z_query: torch.Tensor, 
        z_database: torch.Tensor, 
        top_k: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve top-k supergraphs from database.
        
        Args:
            z_query: Query embedding [1, D] or [B, D]
            z_database: Database embeddings [N, D]
            top_k: Number of results to return
            
        Returns:
            Tuple of (indices, energies) for top-k matches
        """
        # Compute energy to all database entries
        # z_query: [B, D], z_database: [N, D]
        # We need pairwise energies
        
        if z_query.dim() == 1:
            z_query = z_query.unsqueeze(0)
        
        # Broadcast: [B, 1, D] - [1, N, D] = [B, N, D]
        z_q_exp = z_query.unsqueeze(1)  # [B, 1, D]
        z_db_exp = z_database.unsqueeze(0)  # [1, N, D]
        
        violation = torch.relu(z_q_exp - z_db_exp)  # [B, N, D]
        energies = torch.sum(violation ** 2, dim=-1)  # [B, N]
        
        # Get top-k (lowest energy = most likely supergraph)
        top_energies, top_indices = torch.topk(energies, top_k, dim=-1, largest=False)
        
        return top_indices, top_energies


# Backward compatibility alias
GraphEncoder = GINEncoder
