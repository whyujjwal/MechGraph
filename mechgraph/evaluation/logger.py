"""
Evaluation Logger for MechGraph.

Logs all metrics needed for paper tables during testing.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List, Any


class EvaluationLogger:
    """
    Comprehensive logger for all metrics needed in paper tables.
    
    Tracks per-sample predictions and computes aggregate metrics
    for accuracy, validity, retrieval performance, and text similarity.
    
    Args:
        output_dir: Directory to save evaluation results
    """
    
    def __init__(self, output_dir: str = "evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()
        
        print(f"📊 Evaluation Logger initialized")
        print(f"   Output directory: {self.output_dir}")
    
    def log_prediction(
        self,
        sample_id: str,
        reaction_smiles: str,
        ground_truth: str,
        prediction: str,
        is_exact_match: bool,
        is_chemically_valid: bool,
        retrieval_time_ms: float,
        retrieved_rank: int,
        split_type: str,
        bleu_score: float,
        levenshtein_distance: float,
        additional_metrics: Optional[Dict] = None
    ) -> None:
        """
        Log a single prediction with all required metrics.
        
        Args:
            sample_id: Unique identifier for this test sample
            reaction_smiles: The input reaction SMILES
            ground_truth: The correct mechanism text
            prediction: The model's predicted mechanism
            is_exact_match: Boolean - exact text match?
            is_chemically_valid: Boolean - chemically valid output?
            retrieval_time_ms: Time taken for retrieval (milliseconds)
            retrieved_rank: Rank of correct template in retrieval (0-indexed)
            split_type: "In-Distribution" or "OOD"
            bleu_score: BLEU-4 score for this prediction
            levenshtein_distance: Normalized Levenshtein distance
            additional_metrics: Dict of any other metrics
        """
        entry = {
            'sample_id': sample_id,
            'timestamp': datetime.now().isoformat(),
            'reaction_smiles': reaction_smiles,
            'ground_truth': ground_truth,
            'prediction': prediction,
            
            # Boolean metrics
            'is_exact_match': is_exact_match,
            'is_chemically_valid': is_chemically_valid,
            
            # Retrieval metrics
            'retrieval_time_ms': retrieval_time_ms,
            'retrieved_rank': retrieved_rank,
            'recall_at_1': retrieved_rank == 0,
            'recall_at_5': retrieved_rank < 5,
            'recall_at_10': retrieved_rank < 10,
            
            # Dataset split
            'split_type': split_type,
            
            # Text similarity metrics
            'bleu_score': bleu_score,
            'levenshtein_distance': levenshtein_distance,
        }
        
        if additional_metrics:
            entry.update(additional_metrics)
        
        self.results.append(entry)
    
    def compute_aggregate_metrics(self) -> Dict[str, float]:
        """Compute aggregate metrics across all logged predictions."""
        if not self.results:
            return {}
        
        total = len(self.results)
        
        metrics = {
            # Accuracy metrics
            'top1_accuracy': sum(r['is_exact_match'] for r in self.results) / total * 100,
            'mechanism_validity': sum(r['is_chemically_valid'] for r in self.results) / total * 100,
            
            # Retrieval metrics
            'recall_at_1': sum(r['recall_at_1'] for r in self.results) / total * 100,
            'recall_at_5': sum(r['recall_at_5'] for r in self.results) / total * 100,
            'recall_at_10': sum(r['recall_at_10'] for r in self.results) / total * 100,
            'avg_retrieval_time_ms': sum(r['retrieval_time_ms'] for r in self.results) / total,
            'mrr': sum(1.0 / (r['retrieved_rank'] + 1) for r in self.results) / total,
            
            # Text similarity
            'avg_bleu_score': sum(r['bleu_score'] for r in self.results) / total,
            'avg_levenshtein': sum(r['levenshtein_distance'] for r in self.results) / total,
            
            # Split counts
            'in_dist_count': sum(1 for r in self.results if r['split_type'] == 'In-Distribution'),
            'ood_count': sum(1 for r in self.results if r['split_type'] == 'OOD'),
        }
        
        # Compute split-specific metrics
        in_dist = [r for r in self.results if r['split_type'] == 'In-Distribution']
        ood = [r for r in self.results if r['split_type'] == 'OOD']
        
        if in_dist:
            metrics['in_dist_accuracy'] = sum(r['is_exact_match'] for r in in_dist) / len(in_dist) * 100
            metrics['in_dist_validity'] = sum(r['is_chemically_valid'] for r in in_dist) / len(in_dist) * 100
        
        if ood:
            metrics['ood_accuracy'] = sum(r['is_exact_match'] for r in ood) / len(ood) * 100
            metrics['ood_validity'] = sum(r['is_chemically_valid'] for r in ood) / len(ood) * 100
            
            if in_dist:
                metrics['ood_performance_drop'] = metrics['ood_accuracy'] - metrics['in_dist_accuracy']
        
        return metrics
    
    def save_results(self, filename: Optional[str] = None) -> Path:
        """Save all logged results to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_results_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        data = {
            'metadata': {
                'total_samples': len(self.results),
                'evaluation_duration_seconds': time.time() - self.start_time,
                'timestamp': datetime.now().isoformat()
            },
            'aggregate_metrics': self.compute_aggregate_metrics(),
            'individual_results': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n✅ Results saved to {output_path}")
        return output_path
    
    def print_summary(self) -> None:
        """Print a summary of evaluation results."""
        metrics = self.compute_aggregate_metrics()
        
        print("\n" + "=" * 70)
        print("📊 EVALUATION SUMMARY")
        print("=" * 70)
        print(f"\nTotal Samples Evaluated: {len(self.results)}")
        print(f"  • In-Distribution: {metrics.get('in_dist_count', 0)}")
        print(f"  • Out-of-Distribution: {metrics.get('ood_count', 0)}")
        
        print(f"\n🎯 Accuracy Metrics:")
        print(f"  • Top-1 Accuracy: {metrics['top1_accuracy']:.2f}%")
        print(f"  • Mechanism Validity: {metrics['mechanism_validity']:.2f}%")
        
        if 'in_dist_accuracy' in metrics and 'ood_accuracy' in metrics:
            print(f"\n📊 Generalization:")
            print(f"  • In-Distribution Accuracy: {metrics['in_dist_accuracy']:.2f}%")
            print(f"  • OOD Accuracy: {metrics['ood_accuracy']:.2f}%")
            print(f"  • Performance Drop: {metrics.get('ood_performance_drop', 0):.2f}%")
        
        print(f"\n🔍 Retrieval Performance:")
        print(f"  • Recall@1: {metrics['recall_at_1']:.2f}%")
        print(f"  • Recall@5: {metrics['recall_at_5']:.2f}%")
        print(f"  • Recall@10: {metrics['recall_at_10']:.2f}%")
        print(f"  • MRR: {metrics['mrr']:.4f}")
        print(f"  • Avg Retrieval Time: {metrics['avg_retrieval_time_ms']:.2f} ms")
        
        print(f"\n📝 Text Similarity:")
        print(f"  • BLEU-4: {metrics['avg_bleu_score']:.4f}")
        print(f"  • Levenshtein Distance: {metrics['avg_levenshtein']:.4f}")
        print("=" * 70 + "\n")


if __name__ == "__main__":
    # Demo usage
    logger = EvaluationLogger()
    
    logger.log_prediction(
        sample_id="test_001",
        reaction_smiles="CC(=O)Cl.c1ccccc1>>CC(=O)c1ccccc1",
        ground_truth="Nucleophilic attack on carbonyl carbon",
        prediction="Nucleophilic attack on carbonyl carbon",
        is_exact_match=True,
        is_chemically_valid=True,
        retrieval_time_ms=67.3,
        retrieved_rank=0,
        split_type="In-Distribution",
        bleu_score=1.0,
        levenshtein_distance=0.0
    )
    
    logger.log_prediction(
        sample_id="test_002",
        reaction_smiles="C=C.BrBr>>BrCCBr",
        ground_truth="Electrophilic addition across double bond",
        prediction="Electrophilic addition to alkene",
        is_exact_match=False,
        is_chemically_valid=True,
        retrieval_time_ms=72.1,
        retrieved_rank=1,
        split_type="OOD",
        bleu_score=0.78,
        levenshtein_distance=0.15
    )
    
    logger.print_summary()
    logger.save_results()
