#!/usr/bin/env python3
"""
Inference script for MechGraph model with NeuroMatch retrieval.

Pipeline:
1. Convert input SMILES to graph
2. Retrieve similar structures from database using NeuroMatch
3. Generate mechanism prediction using LLM

Usage:
    python scripts/inference.py --smiles "c1ccccc1"
    python scripts/inference.py --checkpoint checkpoints/mechgraph_final.pt
    python scripts/inference.py --smiles "CC(=O)Cl" --retrieve --database_file data/pubchem-10m.txt
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch_geometric.data import Batch
from transformers import AutoTokenizer
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel, GINEncoder, NeuroMatch
from mechgraph.data import MoleculeProcessor


class MechGraphInference:
    """
    Inference engine for MechGraph with retrieval capabilities.
    
    Supports:
    - Direct mechanism generation from SMILES
    - NeuroMatch-based subgraph retrieval
    - Retrieval-augmented generation (RAG)
    """
    
    def __init__(
        self,
        llm_path: str = "microsoft/phi-2",
        checkpoint_path: Optional[str] = None,
        neuromatch_path: Optional[str] = None,
        device: str = "auto",
        graph_hidden_dim: int = 256,
        num_gnn_layers: int = 5,
        num_query_tokens: int = 8
    ):
        """
        Initialize the inference engine.
        
        Args:
            llm_path: Path to LLM model
            checkpoint_path: Path to MechGraph checkpoint
            neuromatch_path: Path to NeuroMatch checkpoint (for retrieval)
            device: Device to use ('auto', 'cuda', 'mps', 'cpu')
            graph_hidden_dim: Hidden dim for graph encoder
            num_gnn_layers: Number of GNN layers
            num_query_tokens: Number of graph tokens
        """
        # Setup device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        self.processor = MoleculeProcessor(add_hydrogens=False)
        self.graph_hidden_dim = graph_hidden_dim
        self.num_gnn_layers = num_gnn_layers
        
        # Load MechGraph model
        print(f"Loading MechGraph from {llm_path}...")
        self.model = MechGraphModel(
            llm_path=llm_path,
            freeze_llm=True,
            node_feature_dim=1,
            graph_hidden_dim=graph_hidden_dim,
            num_gnn_layers=num_gnn_layers,
            num_query_tokens=num_query_tokens,
            use_cross_attention=True
        ).to(self.device)
        
        # Load checkpoint if provided
        if checkpoint_path and Path(checkpoint_path).exists():
            print(f"Loading checkpoint from {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.graph_encoder.load_state_dict(ckpt['graph_encoder'])
            self.model.projector.load_state_dict(ckpt['projector'])
            print("Checkpoint loaded successfully")
        
        # Load NeuroMatch for retrieval
        self.neuromatch = None
        if neuromatch_path and Path(neuromatch_path).exists():
            print(f"Loading NeuroMatch from {neuromatch_path}")
            nm_ckpt = torch.load(neuromatch_path, map_location=self.device)
            
            encoder = GINEncoder(
                input_dim=1,
                hidden_dim=nm_ckpt.get('graph_hidden_dim', graph_hidden_dim),
                output_dim=nm_ckpt.get('graph_hidden_dim', graph_hidden_dim),
                num_layers=nm_ckpt.get('num_gnn_layers', num_gnn_layers)
            ).to(self.device)
            encoder.load_state_dict(nm_ckpt['encoder'])
            
            self.neuromatch = NeuroMatch(encoder).to(self.device)
            self.neuromatch.eval()
            print("NeuroMatch loaded successfully")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Database for retrieval
        self.database_embeddings = None
        self.database_smiles = None
        
        self.model.eval()
    
    def build_database(
        self, 
        smiles_list: List[str],
        batch_size: int = 32
    ):
        """
        Build embedding database for retrieval.
        
        Args:
            smiles_list: List of SMILES strings
            batch_size: Batch size for encoding
        """
        if self.neuromatch is None:
            print("Warning: NeuroMatch not loaded, cannot build database")
            return
        
        print(f"Building database from {len(smiles_list)} molecules...")
        
        embeddings = []
        valid_smiles = []
        
        # Process in batches
        graphs = []
        current_smiles = []
        
        for smiles in tqdm(smiles_list, desc="Processing molecules"):
            graph = self.processor.smiles_to_graph(smiles)
            if graph is not None:
                graphs.append(graph)
                current_smiles.append(smiles)
                
                if len(graphs) >= batch_size:
                    batch = Batch.from_data_list(graphs).to(self.device)
                    with torch.no_grad():
                        emb = self.neuromatch.encoder(
                            batch.x, batch.edge_index, batch.batch
                        )
                    embeddings.append(emb.cpu())
                    valid_smiles.extend(current_smiles)
                    graphs = []
                    current_smiles = []
        
        # Process remaining
        if graphs:
            batch = Batch.from_data_list(graphs).to(self.device)
            with torch.no_grad():
                emb = self.neuromatch.encoder(
                    batch.x, batch.edge_index, batch.batch
                )
            embeddings.append(emb.cpu())
            valid_smiles.extend(current_smiles)
        
        self.database_embeddings = torch.cat(embeddings, dim=0)
        self.database_smiles = valid_smiles
        
        print(f"Database built with {len(self.database_smiles)} molecules")
    
    def load_database(self, file_path: str, max_molecules: int = 10000):
        """
        Load database from file.
        
        Args:
            file_path: Path to SMILES file (one per line)
            max_molecules: Maximum molecules to load
        """
        smiles_list = []
        with open(file_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= max_molecules:
                    break
                smiles = line.strip()
                if smiles:
                    smiles_list.append(smiles)
        
        self.build_database(smiles_list)
    
    def retrieve(
        self, 
        smiles: str, 
        top_k: int = 5,
        threshold: float = 1.0
    ) -> List[Tuple[str, float]]:
        """
        Retrieve similar molecules using NeuroMatch.
        
        Finds molecules where the query could be a subgraph.
        
        Args:
            smiles: Query SMILES
            top_k: Number of results to return
            threshold: Energy threshold
            
        Returns:
            List of (smiles, energy) tuples
        """
        if self.neuromatch is None or self.database_embeddings is None:
            return []
        
        # Encode query
        graph = self.processor.smiles_to_graph(smiles)
        if graph is None:
            return []
        
        batch = Batch.from_data_list([graph]).to(self.device)
        
        with torch.no_grad():
            z_query = self.neuromatch.encoder(
                batch.x, batch.edge_index, batch.batch
            )
            
            # Retrieve from database
            indices, energies = self.neuromatch.retrieve(
                z_query, 
                self.database_embeddings.to(self.device),
                top_k=top_k
            )
        
        results = []
        for idx, energy in zip(indices[0].cpu().tolist(), energies[0].cpu().tolist()):
            if energy < threshold:
                results.append((self.database_smiles[idx], energy))
        
        return results
    
    def predict(
        self,
        smiles: str,
        prompt: str = "Predict the reaction mechanism:",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_retrieval: bool = False,
        top_k_retrieval: int = 3
    ) -> dict:
        """
        Generate mechanism prediction for a molecule.
        
        Args:
            smiles: Input SMILES string
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            use_retrieval: Whether to use retrieval augmentation
            top_k_retrieval: Number of retrieved examples
            
        Returns:
            Dictionary with prediction and metadata
        """
        result = {
            "smiles": smiles,
            "retrieved": [],
            "prompt": prompt,
            "prediction": "",
            "error": None
        }
        
        # Convert SMILES to graph
        graph = self.processor.smiles_to_graph(smiles)
        if graph is None:
            result["error"] = "Could not parse SMILES"
            return result
        
        # Retrieval augmentation
        if use_retrieval and self.neuromatch is not None and self.database_embeddings is not None:
            retrieved = self.retrieve(smiles, top_k=top_k_retrieval)
            result["retrieved"] = retrieved
            
            # Augment prompt with retrieved examples
            if retrieved:
                examples = "\n".join([f"- {s} (similarity: {1-e:.2f})" for s, e in retrieved])
                prompt = f"Similar molecules:\n{examples}\n\n{prompt}"
        
        result["prompt"] = prompt
        
        # Create batch
        batch = Batch.from_data_list([graph]).to(self.device)
        
        # Generate
        try:
            with torch.no_grad():
                prediction = self.model.generate(
                    batch,
                    self.tokenizer,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p
                )
            result["prediction"] = prediction
        except Exception as e:
            result["error"] = str(e)
        
        return result
    
    def get_embedding(self, smiles: str) -> Optional[torch.Tensor]:
        """
        Get the order embedding for a molecule.
        
        Args:
            smiles: SMILES string
            
        Returns:
            Embedding tensor or None if failed
        """
        graph = self.processor.smiles_to_graph(smiles)
        if graph is None:
            return None
        
        batch = Batch.from_data_list([graph]).to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_graph_embedding(batch)
        
        return embedding.cpu()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MechGraph Inference")
    parser.add_argument(
        "--smiles", 
        type=str, 
        default="c1ccccc1",
        help="SMILES string to process"
    )
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default=None,
        help="Path to MechGraph checkpoint"
    )
    parser.add_argument(
        "--neuromatch_ckpt",
        type=str,
        default=None,
        help="Path to NeuroMatch checkpoint"
    )
    parser.add_argument(
        "--llm_path", 
        type=str, 
        default="./models/phi-2",
        help="Path or name of the LLM"
    )
    parser.add_argument(
        "--retrieve",
        action="store_true",
        help="Use retrieval augmentation"
    )
    parser.add_argument(
        "--database_file",
        type=str,
        default=None,
        help="Path to SMILES database for retrieval"
    )
    parser.add_argument(
        "--max_database",
        type=int,
        default=5000,
        help="Maximum database size"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Predict the reaction mechanism:",
        help="Generation prompt"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )
    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()
    
    print("=" * 60)
    print("MechGraph Inference Pipeline")
    print("=" * 60)
    
    # Initialize inference engine
    engine = MechGraphInference(
        llm_path=args.llm_path,
        checkpoint_path=args.checkpoint,
        neuromatch_path=args.neuromatch_ckpt
    )
    
    # Load database for retrieval
    if args.retrieve and args.database_file:
        engine.load_database(args.database_file, args.max_database)
    
    # Test molecules
    test_molecules = [args.smiles] if args.smiles else [
        "c1ccccc1",      # Benzene
        "CC(=O)O",       # Acetic acid
        "CCO",           # Ethanol
        "CC(=O)Cl",      # Acetyl chloride
        "c1ccc2ccccc2c1" # Naphthalene
    ]
    
    print("\n" + "=" * 60)
    print("Running Inference")
    print("=" * 60)
    
    for smiles in test_molecules:
        print(f"\n{'='*40}")
        print(f"SMILES: {smiles}")
        print('='*40)
        
        result = engine.predict(
            smiles,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            use_retrieval=args.retrieve
        )
        
        if result["error"]:
            print(f"Error: {result['error']}")
        else:
            if result["retrieved"]:
                print("\nRetrieved molecules:")
                for s, e in result["retrieved"]:
                    print(f"  - {s} (energy: {e:.4f})")
            
            print(f"\nPrompt: {result['prompt'][:100]}...")
            print(f"\nPrediction:\n{result['prediction']}")
    
    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
