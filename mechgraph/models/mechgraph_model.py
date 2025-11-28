"""
Main MechGraph model combining GNN encoder with LLM backbone.

Architecture:
1. GINEncoder: Encodes molecular graphs with order embedding support
2. Graph2TokenProjector: Converts variable-sized graphs to fixed tokens via cross-attention
3. Frozen LLM: Language model backbone (e.g., Phi-2)

Training Stages:
- Stage 1: NeuroMatch pre-training (subgraph retrieval)
- Stage 2: Alignment training (graph-text pairs)
- Stage 3: Instruction tuning (reaction mechanisms)
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from mechgraph.models.graph_encoder import GINEncoder
from mechgraph.models.projector import Graph2TokenProjector, SimpleProjector


class MechGraphModel(nn.Module):
    """
    The full neuro-symbolic architecture combining GNN and LLM.
    
    This model bridges molecular graph representations with language model
    token spaces through the Graph2Token projector, enabling multimodal 
    understanding of chemical structures and mechanisms.
    
    Args:
        llm_path: Path or name of the HuggingFace LLM to use
        freeze_llm: Whether to freeze LLM parameters (default: True)
        node_feature_dim: Dimension of node features (default: 1)
        graph_hidden_dim: Hidden dimension for graph encoder (default: 256)
        num_gnn_layers: Number of GNN layers (default: 5)
        num_query_tokens: Number of graph tokens for LLM (default: 8)
        use_cross_attention: Use Graph2Token (True) or SimpleProjector (False)
    """
    
    def __init__(
        self, 
        llm_path: str = "microsoft/phi-2", 
        freeze_llm: bool = True,
        node_feature_dim: int = 1,
        graph_hidden_dim: int = 256,
        num_gnn_layers: int = 5,
        num_query_tokens: int = 8,
        use_cross_attention: bool = True
    ):
        super().__init__()
        
        self.llm_path = llm_path
        self.graph_hidden_dim = graph_hidden_dim
        self.num_query_tokens = num_query_tokens
        self.use_cross_attention = use_cross_attention
        
        # 1. LLM Backbone - use AutoModel for compatibility
        print(f"Loading LLM from {llm_path}...")
        config = AutoConfig.from_pretrained(llm_path, trust_remote_code=True)
        self.llm = AutoModel.from_pretrained(
            llm_path, 
            config=config,
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        self.llm_hidden_size = config.hidden_size
        print(f"LLM hidden size: {self.llm_hidden_size}")
        
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            print("LLM backbone frozen.")

        # 2. GIN Encoder (5 layers as per specification)
        self.graph_encoder = GINEncoder(
            input_dim=node_feature_dim,
            hidden_dim=graph_hidden_dim,
            output_dim=graph_hidden_dim,
            num_layers=num_gnn_layers,
            dropout=0.1
        )
        
        # 3. Graph2Token Projector (cross-attention based)
        if use_cross_attention:
            self.projector = Graph2TokenProjector(
                graph_hidden_dim=graph_hidden_dim,
                llm_hidden_dim=self.llm_hidden_size,
                num_query_tokens=num_query_tokens,
                num_heads=8,
                dropout=0.1
            )
        else:
            # Fallback to simple projector
            self.projector = SimpleProjector(
                graph_hidden_dim=graph_hidden_dim,
                llm_hidden_dim=self.llm_hidden_size,
                num_tokens=num_query_tokens
            )
        
        # Standard Causal LM loss
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Ensure consistency in dtype
        if self.llm.dtype == torch.float16:
            print("Casting GNN and Projector to float16 for consistency...")
            self.graph_encoder = self.graph_encoder.half()
            self.projector = self.projector.half()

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
        
        # Ensure graph features match model dtype
        target_dtype = self.llm.dtype
        if graph_batch.x.dtype != target_dtype:
            graph_batch.x = graph_batch.x.to(dtype=target_dtype)

        # --- A. Process Graphs ---
        if self.use_cross_attention:
            # Get node-level features for cross-attention
            node_features = self.graph_encoder.get_node_features(
                graph_batch.x, 
                graph_batch.edge_index, 
                graph_batch.batch
            )
            # Graph2Token: [B, num_query_tokens, llm_hidden_dim]
            graph_tokens = self.projector(node_features, graph_batch.batch)
        else:
            # Get pooled graph embedding
            graph_feats = self.graph_encoder(
                graph_batch.x, 
                graph_batch.edge_index, 
                graph_batch.batch
            )
            # Simple projector: [B, num_query_tokens, llm_hidden_dim]
            graph_tokens = self.projector(graph_feats)
        
        # --- B. Process Text ---
        embed_tokens = self.llm.get_input_embeddings()
        text_embeddings = embed_tokens(text_input_ids)
        
        # --- C. Multimodal Fusion (Concatenation) ---
        # Prepend graph tokens to text tokens
        # graph_tokens: [B, M, llm_hidden_dim]
        # text_embeddings: [B, Seq_Len, llm_hidden_dim]
        inputs_embeds = torch.cat([graph_tokens, text_embeddings], dim=1)
        
        # Adjust attention mask for graph tokens
        graph_mask = torch.ones(
            (batch_size, self.num_query_tokens), 
            device=device, 
            dtype=text_attention_mask.dtype
        )
        combined_attention_mask = torch.cat([graph_mask, text_attention_mask], dim=1)
        
        # --- D. LLM Forward Pass ---
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_attention_mask,
            output_hidden_states=True
        )
        
        hidden_states = outputs.last_hidden_state

        loss = None
        logits = None
        
        if labels is not None:
            # Project hidden states to vocabulary size
            embed_weights = embed_tokens.weight
            logits = torch.matmul(hidden_states, embed_weights.T)
            
            # Shift logits and labels for next-token prediction
            # Pad labels with -100 for graph tokens
            pad_token = torch.full(
                (batch_size, self.num_query_tokens), 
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
        Get the graph embedding for a batch of graphs (for NeuroMatch retrieval).
        
        Args:
            graph_batch: PyG Batch object
            
        Returns:
            Order embeddings [Batch_Size, graph_hidden_dim]
        """
        return self.graph_encoder(
            graph_batch.x, 
            graph_batch.edge_index, 
            graph_batch.batch
        )
    
    def get_graph_tokens(self, graph_batch) -> torch.Tensor:
        """
        Get the projected graph tokens for a batch of graphs.
        
        Args:
            graph_batch: PyG Batch object
            
        Returns:
            Graph tokens [Batch_Size, num_query_tokens, llm_hidden_dim]
        """
        # Ensure graph features match model dtype
        target_dtype = self.llm.dtype
        if graph_batch.x.dtype != target_dtype:
            graph_batch.x = graph_batch.x.to(dtype=target_dtype)
            
        if self.use_cross_attention:
            node_features = self.graph_encoder.get_node_features(
                graph_batch.x, 
                graph_batch.edge_index, 
                graph_batch.batch
            )
            tokens = self.projector(node_features, graph_batch.batch)
        else:
            graph_feats = self.graph_encoder(
                graph_batch.x, 
                graph_batch.edge_index, 
                graph_batch.batch
            )
            tokens = self.projector(graph_feats)
            
        return tokens
    
    def generate(
        self,
        graph_batch,
        tokenizer,
        prompt: str = "Predict the reaction mechanism:",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> str:
        """
        Generate text given a molecular graph.
        
        Args:
            graph_batch: PyG Batch object
            tokenizer: HuggingFace tokenizer
            prompt: Text prompt to complete
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            
        Returns:
            Generated text string
        """
        device = next(self.parameters()).device
        
        # Get graph tokens
        graph_tokens = self.get_graph_tokens(graph_batch)  # [1, M, hidden]
        
        # Tokenize prompt
        prompt_tokens = tokenizer(
            prompt, 
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=256
        ).to(device)
        
        # Get text embeddings
        embed_tokens = self.llm.get_input_embeddings()
        text_embeds = embed_tokens(prompt_tokens.input_ids)
        
        # Concatenate: [graph_tokens, text_embeds]
        inputs_embeds = torch.cat([graph_tokens, text_embeds], dim=1)
        
        # Create attention mask
        graph_mask = torch.ones(
            (1, self.num_query_tokens), 
            device=device, 
            dtype=torch.long
        )
        attention_mask = torch.cat([graph_mask, prompt_tokens.attention_mask], dim=1)
        
        # Generate autoregressively
        generated_ids = []
        
        for _ in range(max_new_tokens):
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask
            )
            
            # Get logits for last position
            logits = torch.matmul(
                outputs.last_hidden_state[:, -1:, :], 
                embed_tokens.weight.T
            )
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-p sampling
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            
            # Remove tokens with cumulative prob above top_p
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(
                dim=-1, index=sorted_indices, src=sorted_indices_to_remove
            )
            logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs.squeeze(1), num_samples=1)
            
            # Check for EOS
            if next_token.item() == tokenizer.eos_token_id:
                break
            
            generated_ids.append(next_token.item())
            
            # Update inputs for next iteration
            next_embed = embed_tokens(next_token)
            inputs_embeds = torch.cat([inputs_embeds, next_embed], dim=1)
            attention_mask = torch.cat([
                attention_mask, 
                torch.ones((1, 1), device=device, dtype=torch.long)
            ], dim=1)
        
        # Decode generated tokens
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return generated_text
