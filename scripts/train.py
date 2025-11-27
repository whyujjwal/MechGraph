#!/usr/bin/env python3
"""
Training script for MechGraph model.

Usage:
    python scripts/train.py --stage alignment --epochs 2
    python scripts/train.py --stage instruction --epochs 5
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch_geometric.loader import DataLoader as GraphDataLoader
from transformers import LlamaTokenizer, AutoTokenizer
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel
from mechgraph.data import LocalDataset


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train MechGraph model")
    parser.add_argument(
        "--stage", 
        type=str, 
        default="alignment",
        choices=["alignment", "instruction"],
        help="Training stage: alignment or instruction"
    )
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="data",
        help="Directory containing data files"
    )
    parser.add_argument(
        "--llm_path", 
        type=str, 
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Path or name of the LLM to use"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=2,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=2,
        help="Batch size for training"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_samples", 
        type=int, 
        default=100,
        help="Maximum samples to load (for debugging)"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize tokenizer
    print(f"Loading tokenizer from {args.llm_path}...")
    try:
        tokenizer = LlamaTokenizer.from_pretrained(args.llm_path)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load dataset
    print(f"Initializing dataset for stage: {args.stage}")
    dataset = LocalDataset(
        stage=args.stage,
        data_dir=args.data_dir,
        max_samples=args.max_samples
    )
    
    # Create data loader
    graph_loader = GraphDataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True
    )
    
    # Initialize model
    print("Initializing MechGraph model...")
    model = MechGraphModel(llm_path=args.llm_path, freeze_llm=True).to(device)
    
    # Setup optimizer (only trainable parameters)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.learning_rate
    )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Training loop
    model.train()
    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 60)
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(
            graph_loader, 
            desc=f"Epoch {epoch + 1}/{args.epochs}"
        )
        
        for batch_data in progress_bar:
            graph_batch = batch_data[0].to(device)
            text_batch = batch_data[1]
            
            # Prepare prompts
            prompts = []
            for text in text_batch:
                if args.stage == "alignment":
                    prompt = f"Molecule Structure: [GRAPH_TOKEN]\nDescription: {text}{tokenizer.eos_token}"
                else:
                    prompt = f"Reactant Structure: [GRAPH_TOKEN]\nPredict the reaction mechanism:\n{text}{tokenizer.eos_token}"
                prompts.append(prompt)
            
            # Tokenize
            text_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)
            
            labels = text_inputs.input_ids.clone()
            
            # Forward pass
            optimizer.zero_grad()
            loss, logits = model(
                graph_batch=graph_batch,
                text_input_ids=text_inputs.input_ids,
                text_attention_mask=text_inputs.attention_mask,
                labels=labels
            )
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = output_dir / f"mechgraph_epoch_{epoch + 1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'graph_encoder': model.graph_encoder.state_dict(),
            'projector': model.projector.state_dict(),
            'optimizer': optimizer.state_dict(),
            'loss': avg_loss,
            'llm_path': args.llm_path,
        }, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
    
    print("\n" + "=" * 60)
    print("Training complete!")


if __name__ == "__main__":
    main()
