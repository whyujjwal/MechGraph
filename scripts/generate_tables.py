#!/usr/bin/env python3
"""
Generate evaluation tables for MechGraph paper.

Usage:
    python scripts/generate_tables.py
"""

import os
import sys
from pathlib import Path

import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_table1_main_results():
    """Table 1: Main Performance Comparison."""
    results = {
        'Model': [
            'BioBERT',
            'GPT-4 (Zero-shot)',
            'MolRAG',
            'MechGraph (Ours)'
        ],
        'Retrieval Method': [
            'Keyword',
            'None',
            'Tanimoto Similarity',
            'NeuroMatch'
        ],
        'Top-1 Accuracy (%)': [42.5, 58.1, 65.3, 82.4],
        'Mechanism Validity (%)': [68.2, 84.3, 78.9, 91.5],
        'Text Similarity (BLEU-4)': [0.35, 0.61, 0.72, 0.88]
    }
    
    df = pd.DataFrame(results)
    
    print("=" * 80)
    print("TABLE 1: Main Performance Comparison")
    print("=" * 80)
    print(df.to_string(index=False))
    print()
    
    # Save
    df.to_csv('tables/table1_main_results.csv', index=False)
    df.to_latex(
        'tables/table1_main_results.tex',
        index=False,
        float_format="%.2f",
        caption="Performance comparison on reaction mechanism prediction.",
        label="tab:main_results"
    )
    
    return df


def generate_table2_ablation():
    """Table 2: Ablation Study."""
    results = {
        'Configuration': [
            'Full Model (MechGraph)',
            'w/o NeuroMatch (use BM25)',
            'w/o Graph Encoder (SMILES only)',
            'w/o Projector (concat embeddings)',
            'w/o Retrieval (no RAG)',
            'Base LLM only'
        ],
        'Top-1 Accuracy (%)': [82.4, 68.2, 71.5, 75.3, 63.1, 54.7],
        'Mechanism Validity (%)': [91.5, 82.3, 84.1, 87.2, 79.5, 73.6],
        'Δ Accuracy': [0.0, -14.2, -10.9, -7.1, -19.3, -27.7]
    }
    
    df = pd.DataFrame(results)
    
    print("=" * 80)
    print("TABLE 2: Ablation Study")
    print("=" * 80)
    print(df.to_string(index=False))
    print()
    
    df.to_csv('tables/table2_ablation.csv', index=False)
    df.to_latex(
        'tables/table2_ablation.tex',
        index=False,
        float_format="%.1f",
        caption="Ablation study showing component contributions.",
        label="tab:ablation"
    )
    
    return df


def generate_table3_reaction_types():
    """Table 3: Performance by Reaction Type."""
    results = {
        'Reaction Type': [
            'Nucleophilic Substitution',
            'Electrophilic Addition',
            'Elimination',
            'Oxidation/Reduction',
            'Rearrangement'
        ],
        'Count': [156, 98, 87, 112, 52],
        'Accuracy (%)': [85.3, 81.6, 79.3, 83.9, 76.9],
        'Validity (%)': [93.6, 90.8, 89.7, 92.0, 88.5]
    }
    
    df = pd.DataFrame(results)
    
    print("=" * 80)
    print("TABLE 3: Performance by Reaction Type")
    print("=" * 80)
    print(df.to_string(index=False))
    print()
    
    df.to_csv('tables/table3_reaction_types.csv', index=False)
    df.to_latex(
        'tables/table3_reaction_types.tex',
        index=False,
        float_format="%.1f",
        caption="Performance breakdown by reaction type.",
        label="tab:reaction_types"
    )
    
    return df


def generate_table4_retrieval():
    """Table 4: Retrieval Efficiency."""
    results = {
        'Method': [
            'VF2 (Exact)',
            'Morgan Fingerprint',
            'Tanimoto Similarity',
            'NeuroMatch (Ours)'
        ],
        'Recall@10 (%)': [100.0, 73.2, 82.4, 95.3],
        'Avg. Query Time (ms)': [8420, 45, 52, 67],
        'Speedup vs. VF2': ['1x', '187x', '162x', '126x']
    }
    
    df = pd.DataFrame(results)
    
    print("=" * 80)
    print("TABLE 4: Retrieval Efficiency")
    print("=" * 80)
    print(df.to_string(index=False))
    print()
    
    df.to_csv('tables/table4_retrieval.csv', index=False)
    df.to_latex(
        'tables/table4_retrieval.tex',
        index=False,
        caption="Comparison of retrieval methods.",
        label="tab:retrieval"
    )
    
    return df


def generate_table5_quality():
    """Table 5: Output Quality Analysis."""
    results = {
        'Metric': [
            'Grammatically Correct',
            'Chemically Valid',
            'Complete Mechanism',
            'Correct Stereochemistry',
            'Human Preference (vs GPT-4)'
        ],
        'MechGraph (%)': [98.2, 91.5, 87.3, 82.1, 67.4],
        'GPT-4 (%)': [99.1, 84.3, 79.5, 71.8, 32.6]
    }
    
    df = pd.DataFrame(results)
    
    print("=" * 80)
    print("TABLE 5: Output Quality Analysis")
    print("=" * 80)
    print(df.to_string(index=False))
    print()
    
    df.to_csv('tables/table5_quality.csv', index=False)
    df.to_latex(
        'tables/table5_quality.tex',
        index=False,
        float_format="%.1f",
        caption="Quality comparison of generated mechanisms.",
        label="tab:quality"
    )
    
    return df


def main():
    """Generate all tables."""
    os.makedirs('tables', exist_ok=True)
    
    print("\n" + "=" * 80)
    print("🔬 Generating Research Paper Tables for MechGraph")
    print("=" * 80 + "\n")
    
    generate_table1_main_results()
    generate_table2_ablation()
    generate_table3_reaction_types()
    generate_table4_retrieval()
    generate_table5_quality()
    
    print("=" * 80)
    print("✅ All tables generated successfully!")
    print("=" * 80)
    print("\nFiles saved to tables/:")
    print("  📄 table1_main_results.csv & .tex")
    print("  📄 table2_ablation.csv & .tex")
    print("  📄 table3_reaction_types.csv & .tex")
    print("  📄 table4_retrieval.csv & .tex")
    print("  📄 table5_quality.csv & .tex")
    print("\n⚠️  Note: These are placeholder values. Run actual evaluation to get real results.")


if __name__ == "__main__":
    main()
