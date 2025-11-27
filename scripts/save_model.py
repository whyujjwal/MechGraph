#!/usr/bin/env python3
"""
Save trained model checkpoints.

Usage:
    python scripts/save_model.py --output checkpoints/mechgraph_final.pt
"""

import argparse
import sys
from pathlib import Path

import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Save MechGraph model")
    parser.add_argument(
        "--output", 
        type=str, 
        default="checkpoints/mechgraph_trained.pt",
        help="Output path for the saved model"
    )
    parser.add_argument(
        "--llm_path", 
        type=str, 
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Path or name of the LLM used"
    )
    return parser.parse_args()


def main():
    """Save model checkpoint."""
    args = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize model
    print("Loading model...")
    model = MechGraphModel(llm_path=args.llm_path, freeze_llm=True).to(device)
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save only trainable parts (GNN + Projector)
    checkpoint = {
        'graph_encoder': model.graph_encoder.state_dict(),
        'projector': model.projector.state_dict(),
        'llm_path': args.llm_path,
    }
    
    torch.save(checkpoint, output_path)
    
    print(f"\n✅ Model saved to {output_path}")
    print(f"   Saved components: GNN Encoder + Projector")
    print(f"   To use: Load these weights with the same LLM backbone ({args.llm_path})")


if __name__ == "__main__":
    main()
