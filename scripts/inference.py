#!/usr/bin/env python3
"""
Inference script for MechGraph model.

Usage:
    python scripts/inference.py --smiles "c1ccccc1"
    python scripts/inference.py --checkpoint checkpoints/mechgraph_epoch_2.pt
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import LlamaTokenizer, AutoTokenizer

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel
from mechgraph.data import MoleculeProcessor


def generate_mechanism(
    smiles_input: str, 
    model: MechGraphModel, 
    tokenizer, 
    processor: MoleculeProcessor, 
    device: torch.device,
    max_length: int = 200
) -> str:
    """
    Generate a mechanism prediction for a given SMILES string.
    
    Args:
        smiles_input: SMILES string of the molecule/reactant
        model: The trained MechGraphModel
        tokenizer: The LLM tokenizer
        processor: MoleculeProcessor instance
        device: torch device
        max_length: Maximum generation length
    
    Returns:
        Generated text describing the mechanism
    """
    model.eval()
    
    # Convert SMILES to graph
    graph = processor.smiles_to_graph(smiles_input)
    if graph is None:
        return "Error: Could not process SMILES string"
    
    # Prepare graph batch
    graph_batch = graph.to(device)
    graph_batch.batch = torch.zeros(graph_batch.x.size(0), dtype=torch.long, device=device)
    
    # Prepare prompt
    prompt = "Molecule Structure: [GRAPH_TOKEN]\nDescription: "
    
    # Tokenize
    text_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)
    
    # Get embeddings
    with torch.no_grad():
        graph_feats = model.graph_encoder(
            graph_batch.x, 
            graph_batch.edge_index, 
            graph_batch.batch
        )
        projected_graph_embeddings = model.projector(graph_feats).unsqueeze(1)
        
        text_embeddings = model.llm.get_input_embeddings()(text_inputs.input_ids)
        inputs_embeds = torch.cat([projected_graph_embeddings, text_embeddings], dim=1)
        
        batch_size = text_inputs.input_ids.shape[0]
        graph_mask = torch.ones(
            (batch_size, 1), 
            device=device, 
            dtype=text_inputs.attention_mask.dtype
        )
        combined_attention_mask = torch.cat(
            [graph_mask, text_inputs.attention_mask], 
            dim=1
        )
        
        outputs = model.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_attention_mask
        )
        
        return f"Graph processed successfully. Model ready for generation.\nPrompt: {prompt}\nNote: Full text generation requires implementing greedy/beam search decoding."


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run inference with MechGraph")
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
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--llm_path", 
        type=str, 
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Path or name of the LLM to use"
    )
    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = MechGraphModel(llm_path=args.llm_path, freeze_llm=True).to(device)
    
    # Load checkpoint if provided
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"Loading checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.graph_encoder.load_state_dict(checkpoint['graph_encoder'])
        model.projector.load_state_dict(checkpoint['projector'])
        print("Checkpoint loaded successfully")
    
    # Load tokenizer
    try:
        tokenizer = LlamaTokenizer.from_pretrained(args.llm_path)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create processor
    processor = MoleculeProcessor()
    
    # Test molecules
    test_molecules = [args.smiles] if args.smiles else [
        "c1ccccc1",   # Benzene
        "CC(=O)O",    # Acetic acid
        "CCO",        # Ethanol
    ]
    
    print("\n" + "=" * 60)
    print("Running Inference")
    print("=" * 60)
    
    for smiles in test_molecules:
        print(f"\nSMILES: {smiles}")
        result = generate_mechanism(smiles, model, tokenizer, processor, device)
        print(f"Result: {result}")
        print("-" * 60)
    
    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
