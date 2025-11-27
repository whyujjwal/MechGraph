import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_mean_pool
from transformers import LlamaModel, LlamaTokenizer

class GraphEncoder(nn.Module):
    """
    A Graph Isomorphism Network (GIN) to encode molecular graphs.
    Based on the MechGraph paper's encoder module.
    """
    def __init__(self, input_node_dim, hidden_dim, output_dim, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        
        # Initial layer
        self.convs.append(GINConv(
            nn.Sequential(nn.Linear(input_node_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        ))
        
        # Subsequent layers
        for _ in range(num_layers - 1):
            self.convs.append(GINConv(
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            ))
            
        self.final_lin = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index, batch_index):
        # x: Node features [Total_Nodes, Input_Dim]
        # edge_index: Connectivity [2, Total_Edges]
        # batch_index: Assigns nodes to graphs in the batch [Total_Nodes]
        
        for conv in self.convs:
            x = conv(x, edge_index)
            x = torch.relu(x)
            
        # Global Pooling: Aggregate node features into one vector per graph
        # Shape: [Batch_Size, Hidden_Dim]
        graph_embeddings = global_mean_pool(x, batch_index)
        
        # Final projection
        return self.final_lin(graph_embeddings)


class MechGraphModel(nn.Module):
    """
    The full neuro-symbolic architecture combining GNN and LLM.
    """
    def __init__(self, llm_path="meta-llama/Llama-2-7b-hf", freeze_llm=True):
        super().__init__()
        
        # 1. LLM Backbone
        print(f"Loading LLM from {llm_path}...")
        self.llm = LlamaModel.from_pretrained(llm_path)
        self.llm_hidden_size = self.llm.config.hidden_size
        
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            print("LLM backbone frozen.")

        # 2. Graph Encoder settings (Must match data_processor.py features)
        node_feature_dim = 1 # E.g., just atomic number
        graph_hidden_dim = 128
        
        self.graph_encoder = GraphEncoder(
            input_node_dim=node_feature_dim,
            hidden_dim=graph_hidden_dim,
            output_dim=graph_hidden_dim,
            num_layers=3
        )
        
        # 3. The Projector
        # Aligns graph dimension with LLM embedding dimension
        self.projector = nn.Linear(graph_hidden_dim, self.llm_hidden_size)
        
        # Standard Causal LM loss
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, graph_batch, text_input_ids, text_attention_mask, labels=None):
        """
        Forward pass constructing the multimodal embedding space.
        """
        batch_size = text_input_ids.shape[0]
        device = text_input_ids.device

        # --- A. Process Graphs ---
        # [Batch_Size, Graph_Hidden_Dim]
        graph_feats = self.graph_encoder(graph_batch.x, graph_batch.edge_index, graph_batch.batch)
        
        # Project to LLM dimension: [Batch_Size, LLM_Hidden_Dim]
        projected_graph_embeddings = self.projector(graph_feats)
        
        # Reshape to [Batch_Size, Sequence_Length=1, LLM_Hidden_Dim] to act as a "token"
        projected_graph_embeddings = projected_graph_embeddings.unsqueeze(1)
        
        # --- B. Process Text ---
        # Get standard text embeddings from the LLM's embedding layer
        # [Batch_Size, Text_Seq_Len, LLM_Hidden_Dim]
        text_embeddings = self.llm.get_input_embeddings()(text_input_ids)
        
        # --- C. Multimodal Fusion (Concatenation) ---
        # We prepend the graph token to the text tokens.
        # New shape: [Batch_Size, 1 + Text_Seq_Len, LLM_Hidden_Dim]
        inputs_embeds = torch.cat([projected_graph_embeddings, text_embeddings], dim=1)
        
        # Adjust attention mask for the added graph token
        graph_mask = torch.ones((batch_size, 1), device=device, dtype=text_attention_mask.dtype)
        combined_attention_mask = torch.cat([graph_mask, text_attention_mask], dim=1)
        
        # --- D. LLM Forward Pass ---
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_attention_mask
        )
        
        hidden_states = outputs.last_hidden_state

        loss = None
        if labels is not None:
            # Project hidden states to vocabulary size to calculate loss
            # (Using the LLM's unembedding head)
            logits = self.llm.embed_tokens.weight.matmul(hidden_states.transpose(1, 2)).transpose(1, 2)
            
            # Shift logits and labels for next-token prediction task
            shift_logits = logits[..., :-1, :].contiguous()
            # Note: We need to align labels with the shifted logits. 
            # The graph token at pos 0 doesn't have a label.
            # We ignore the first label to account for the prepended graph token.
            shift_labels = labels[..., 1:].contiguous()
            
            # Flatten tokens to calculate cross entropy
            loss = self.criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return loss, logits
