#!/usr/bin/env python3
"""
Evaluation script for MechGraph model.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/mechgraph_epoch_2.pt
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import LlamaTokenizer, AutoTokenizer

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel
from mechgraph.data import LocalDataset, MoleculeProcessor
from mechgraph.evaluation import (
    EvaluationLogger,
    calculate_top1_accuracy,
    calculate_bleu4,
    calculate_levenshtein_distance,
    calculate_mechanism_validity,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate MechGraph model")
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default=None,
        help="Path to model checkpoint"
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
        "--max_samples", 
        type=int, 
        default=100,
        help="Maximum samples to evaluate"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="evaluation_results",
        help="Directory to save evaluation results"
    )
    return parser.parse_args()


def main():
    """Main evaluation function."""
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
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = LocalDataset(
        stage="instruction",
        data_dir=args.data_dir,
        max_samples=args.max_samples
    )
    
    # Initialize logger
    logger = EvaluationLogger(output_dir=args.output_dir)
    
    # Evaluation
    model.eval()
    processor = MoleculeProcessor()
    
    predictions = []
    ground_truths = []
    
    print(f"\nEvaluating on {min(args.max_samples, len(test_dataset))} samples...")
    
    with torch.no_grad():
        for i, (graph, text) in enumerate(test_dataset):
            if i >= args.max_samples:
                break
            
            # Placeholder prediction (implement actual generation)
            prediction = f"Predicted mechanism for sample {i}"
            
            predictions.append(prediction)
            ground_truths.append(text)
            
            # Log prediction
            logger.log_prediction(
                sample_id=f"test_{i:04d}",
                reaction_smiles="placeholder",
                ground_truth=text,
                prediction=prediction,
                is_exact_match=(prediction.strip() == text.strip()),
                is_chemically_valid=True,
                retrieval_time_ms=0.0,
                retrieved_rank=0,
                split_type="In-Distribution" if i % 2 == 0 else "OOD",
                bleu_score=calculate_bleu4([prediction], [text]),
                levenshtein_distance=calculate_levenshtein_distance([prediction], [text])
            )
    
    # Calculate metrics
    print("\n" + "=" * 60)
    print("Evaluation Metrics")
    print("=" * 60)
    print(f"Top-1 Accuracy: {calculate_top1_accuracy(predictions, ground_truths):.2f}%")
    print(f"Mechanism Validity: {calculate_mechanism_validity(predictions):.2f}%")
    print(f"BLEU-4: {calculate_bleu4(predictions, ground_truths):.4f}")
    print(f"Levenshtein Distance: {calculate_levenshtein_distance(predictions, ground_truths):.4f}")
    
    # Print and save results
    logger.print_summary()
    logger.save_results()
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
