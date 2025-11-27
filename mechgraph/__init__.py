"""
MechGraph: Neuro-Symbolic Molecular Mechanism Prediction

A multimodal architecture combining Graph Neural Networks (GNN) with 
Large Language Models (LLM) for predicting organic reaction mechanisms.
"""

__version__ = "0.1.0"
__author__ = "MechGraph Team"

from mechgraph.models import MechGraphModel, GraphEncoder
from mechgraph.data import MoleculeProcessor, MechGraphDataset, LocalDataset

__all__ = [
    "MechGraphModel",
    "GraphEncoder", 
    "MoleculeProcessor",
    "MechGraphDataset",
    "LocalDataset",
]
