"""
Main MechGraph model combining GNN encoder with LLM backbone.
"""

import torch
import torch.nn as nn
from transformers import LlamaModel, AutoModel
from mechgraph.models.graph_encoder import GraphEncoder


class MechGraphModel(nn.Module):
    """
    The full neuro-symbolic architecture combining GNN and LLM.
    
    This model bridges molecular graph representations with language model
    token spaces through a learned projector, enabling multimodal understanding
    of chemical structures and mechanisms.
    
    Args:
        llm_path: Path or name of the HuggingFace LLM to use
        freeze_llm: Whether to freeze LLM parameters (default: True)
        node_feature_dim: Dimension of node features (default: 1)
        graph_hidden_dim: Hidden dimension for graph encoder (default: 128)
        num_gnn_layers: Number of GNN layers (default: 3)
    """
    
    def __init__(
        self, 
        llm_path: str = "meta-llama/Llama-2-7b-hf", 
        freeze_llm: bool = True,
        node_feature_dim: int = 1,
        graph_hidden_dim: int = 128,
        num_gnn_layers: int = 3
    ):
        super().__init__()
        
        # 1. LLM Backbone
        print(f"Loading LLM from {llm_path}...")
        try:
            self.llm = LlamaModel.from_pretrained(llm_path)
        except Exception:
            # Fallback to AutoModel for other architectures
            self.llm = AutoModel.from_pretrained(llm_path)
        
        self.llm_hidden_size = self.llm.config.hidden_size
        
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            print("LLM backbone frozen.")

        # 2. Graph Encoder
        self.graph_encoder = GraphEncoder(
            input_node_dim=node_feature_dim,
            hidden_dim=graph_hidden_dim,
            output_dim=graph_hidden_dim,
            num_layers=num_gnn_layers
        )
        
        # 3. The Projector - aligns graph dimension with LLM embedding dimension
        self.projector = nn.Linear(graph_hidden_dim, self.llm_hidden_size)
        
        # Standard Causal LM loss
        self.criterion = nn.CrossEntropyLoss()

    def forward(
        self, 
        graph_batch, 
        text_input_ids: torch.Tensor, 
        text_attention_mask: torch.Tensor, 
        labels: torch.Tensor = None
    ):
        """
        Forward pass constructing the multimodal embedding space.
        
        Args:
            graph_batch: PyG Batch object containing molecular graphs
            text_input_ids: Tokenized text input IDs [B, Seq_Len]
            text_attention_mask: Attention mask for text [B, Seq_Len]
            labels: Target labels for loss computation [B, Seq_Len]
            
        Returns:
            Tuple of (loss, logits) where loss is None if labels not provided
        """
        batch_size = text_input_ids.shape[0]
        device = text_input_ids.device

        # --- A. Process Graphs ---
        graph_feats = self.graph_encoder(
            graph_batch.x, 
            graph_batch.edge_index, 
            graph_batch.batch
        )
        
        # Project to LLM dimension: [Batch_Size, LLM_Hidden_Dim]
        projected_graph_embeddings = self.projector(graph_feats)
        
        # Reshape to [Batch_Size, 1, LLM_Hidden_Dim] to act as a "token"
        projected_graph_embeddings = projected_graph_embeddings.unsqueeze(1)
        
        # --- B. Process Text ---
        text_embeddings = self.llm.get_input_embeddings()(text_input_ids)
        
        # --- C. Multimodal Fusion (Concatenation) ---
        # Prepend the graph token to the text tokens
        inputs_embeds = torch.cat([projected_graph_embeddings, text_embeddings], dim=1)
        
        # Adjust attention mask for the added graph token
        graph_mask = torch.ones(
            (batch_size, 1), 
            device=device, 
            dtype=text_attention_mask.dtype
        )
        combined_attention_mask = torch.cat([graph_mask, text_attention_mask], dim=1)
        
        # --- D. LLM Forward Pass ---
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_attention_mask
        )
        
        hidden_states = outputs.last_hidden_state

        loss = None
        logits = None
        
        if labels is not None:
            # Project hidden states to vocabulary size
            logits = self.llm.embed_tokens.weight.matmul(
                hidden_states.transpose(1, 2)
            ).transpose(1, 2)
            
            # Shift logits and labels for next-token prediction
            pad_token = torch.full(
                (batch_size, 1), 
                -100, 
                dtype=labels.dtype, 
                device=device
            )
            padded_labels = torch.cat([pad_token, labels], dim=1)
            
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = padded_labels[..., 1:].contiguous()
            
            loss = self.criterion(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )

        return loss, logits
    
    def get_graph_embedding(self, graph_batch) -> torch.Tensor:
        """
        Get the projected graph embedding for a batch of graphs.
        
        Args:
            graph_batch: PyG Batch object
            
        Returns:
            Projected embeddings [Batch_Size, LLM_Hidden_Dim]
        """
        graph_feats = self.graph_encoder(
            graph_batch.x, 
            graph_batch.edge_index, 
            graph_batch.batch
        )
        return self.projector(graph_feats)
