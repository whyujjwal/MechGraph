"""
Evaluation metrics for MechGraph model.

Implements metrics needed for paper tables:
- Top-1 Accuracy
- Mechanism Validity  
- Text Similarity (BLEU-4)
- Levenshtein Distance
"""

import math
import re
from collections import Counter
from typing import List, Dict, Any

import torch


def calculate_top1_accuracy(predictions: List[str], ground_truth: List[str]) -> float:
    """
    Calculate Top-1 accuracy: exact match between prediction and ground truth.
    
    Args:
        predictions: List of predicted mechanism texts
        ground_truth: List of ground truth mechanism texts
    
    Returns:
        Accuracy as percentage (0-100)
    """
    if not predictions:
        return 0.0
    correct = sum(
        1 for pred, gt in zip(predictions, ground_truth) 
        if pred.strip() == gt.strip()
    )
    return (correct / len(predictions)) * 100


def calculate_bleu4(predictions: List[str], ground_truth: List[str]) -> float:
    """
    Calculate BLEU-4 score for text similarity.
    
    Args:
        predictions: List of predicted texts
        ground_truth: List of reference texts
    
    Returns:
        Average BLEU-4 score (0-1)
    """
    def get_ngrams(tokens: List[str], n: int) -> List[tuple]:
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    
    def sentence_bleu(pred: str, ref: str, n: int = 4) -> float:
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        
        scores = []
        for i in range(1, n+1):
            pred_ngrams = Counter(get_ngrams(pred_tokens, i))
            ref_ngrams = Counter(get_ngrams(ref_tokens, i))
            
            overlap = sum((pred_ngrams & ref_ngrams).values())
            total = sum(pred_ngrams.values())
            
            if total == 0:
                scores.append(0)
            else:
                scores.append(overlap / total)
        
        # Geometric mean of n-gram precisions
        if all(s > 0 for s in scores):
            return math.exp(sum(math.log(s) for s in scores) / len(scores))
        return 0.0
    
    if not predictions:
        return 0.0
    bleu_scores = [sentence_bleu(pred, gt) for pred, gt in zip(predictions, ground_truth)]
    return sum(bleu_scores) / len(bleu_scores)


def calculate_levenshtein_distance(predictions: List[str], ground_truth: List[str]) -> float:
    """
    Calculate average normalized Levenshtein distance.
    
    Args:
        predictions: List of predicted texts
        ground_truth: List of reference texts
    
    Returns:
        Average normalized distance (0-1, lower is better)
    """
    def levenshtein(s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return levenshtein(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    if not predictions:
        return 0.0
        
    distances = []
    for pred, gt in zip(predictions, ground_truth):
        dist = levenshtein(pred, gt)
        max_len = max(len(pred), len(gt))
        normalized = dist / max_len if max_len > 0 else 0
        distances.append(normalized)
    
    return sum(distances) / len(distances)


def calculate_mechanism_validity(predictions: List[str]) -> float:
    """
    Calculate mechanism validity: Are predictions chemically reasonable?
    
    Checks:
    1. Contains mechanism-related keywords
    2. Has reasonable length (not empty, not too short)
    3. Contains chemical notation patterns
    
    Args:
        predictions: List of predicted mechanism texts
    
    Returns:
        Validity percentage (0-100)
    """
    if not predictions:
        return 0.0
        
    valid_count = 0
    
    mechanism_keywords = [
        'attack', 'electron', 'bond', 'nucleophil', 'electrophil',
        'transfer', 'proton', 'carbonyl', 'intermediate', 'arrow',
        'reaction', 'addition', 'elimination', 'substitution'
    ]
    
    for pred in predictions:
        pred_lower = pred.lower()
        
        # Check 1: Has mechanism keywords
        has_keywords = any(keyword in pred_lower for keyword in mechanism_keywords)
        
        # Check 2: Has reasonable length
        has_length = len(pred.split()) >= 5
        
        # Check 3: Contains chemical patterns
        has_chemistry = bool(re.search(r'[A-Z][a-z]?|[0-9]|\(|\)|=|#', pred))
        
        # Valid if at least 2/3 checks pass
        validity_score = sum([has_keywords, has_length, has_chemistry])
        if validity_score >= 2:
            valid_count += 1
    
    return (valid_count / len(predictions)) * 100


def evaluate_model(
    model, 
    test_dataset, 
    tokenizer, 
    processor, 
    device: torch.device, 
    max_samples: int = 100
) -> Dict[str, float]:
    """
    Run full evaluation on a test dataset.
    
    Args:
        model: The MechGraph model to evaluate
        test_dataset: Dataset to evaluate on
        tokenizer: Tokenizer for text processing
        processor: MoleculeProcessor instance
        device: Torch device
        max_samples: Maximum samples to evaluate
    
    Returns:
        Dictionary of all metrics
    """
    model.eval()
    
    predictions = []
    ground_truths = []
    
    print(f"Evaluating on {min(max_samples, len(test_dataset))} samples...")
    
    with torch.no_grad():
        for i, (graph, text) in enumerate(test_dataset):
            if i >= max_samples:
                break
            
            # Placeholder prediction - implement actual generation
            prediction = f"Predicted mechanism for sample {i}"
            
            predictions.append(prediction)
            ground_truths.append(text)
    
    metrics = {
        'top1_accuracy': calculate_top1_accuracy(predictions, ground_truths),
        'mechanism_validity': calculate_mechanism_validity(predictions),
        'bleu4': calculate_bleu4(predictions, ground_truths),
        'levenshtein_distance': calculate_levenshtein_distance(predictions, ground_truths)
    }
    
    return metrics


if __name__ == "__main__":
    # Test the metrics with dummy data
    predictions = [
        "Nucleophilic attack on carbonyl carbon",
        "Electrophilic addition across double bond",
        "Proton transfer mechanism"
    ]
    
    ground_truth = [
        "Nucleophilic attack on carbonyl carbon",
        "Electrophilic addition to alkene",
        "Proton transfer via base catalysis"
    ]
    
    print("Testing Evaluation Metrics:")
    print(f"Top-1 Accuracy: {calculate_top1_accuracy(predictions, ground_truth):.2f}%")
    print(f"Mechanism Validity: {calculate_mechanism_validity(predictions):.2f}%")
    print(f"BLEU-4: {calculate_bleu4(predictions, ground_truth):.4f}")
    print(f"Levenshtein Distance: {calculate_levenshtein_distance(predictions, ground_truth):.4f}")
