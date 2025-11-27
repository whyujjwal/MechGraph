"""
Dataset classes for MechGraph training.
"""

import os
import csv
import json
from typing import Optional, Tuple, Iterator

import torch
from torch.utils.data import IterableDataset, Dataset
from datasets import load_dataset

from mechgraph.data.processor import MoleculeProcessor


class MechGraphDataset(IterableDataset):
    """
    Iterable dataset loader for MechGraph training with HuggingFace datasets.
    
    Supports two stages:
    1. 'alignment': Loads molecule-description pairs (e.g., from PubChem).
    2. 'instruction': Loads reaction-mechanism pairs (e.g., from PMechDB).
    
    Args:
        stage: Training stage ('alignment' or 'instruction')
        dataset_name: HuggingFace dataset name for alignment stage
        dataset_path: Path to local JSON file for instruction stage
        split: Dataset split to use
        streaming: Whether to stream the dataset
    """
    
    def __init__(
        self, 
        stage: str = "alignment", 
        dataset_name: str = "pubchem_10m", 
        dataset_path: Optional[str] = None, 
        split: str = "train", 
        streaming: bool = True
    ):
        super().__init__()
        self.stage = stage
        self.processor = MoleculeProcessor()
        self.streaming = streaming
        
        if stage == "alignment":
            print(f"Loading {dataset_name} for alignment stage...")
            try:
                self.hf_dataset = load_dataset(dataset_name, split=split, streaming=streaming)
            except Exception as e:
                print(f"Error loading {dataset_name}: {e}")
                print("Falling back to dummy data for alignment.")
                self.hf_dataset = [
                    {"smiles": "c1ccccc1", "text": "Benzene is an aromatic hydrocarbon."},
                    {"smiles": "CC(=O)O", "text": "Acetic acid is a simple carboxylic acid."}
                ]
                self.streaming = False

        elif stage == "instruction":
            print(f"Loading PMechDB from {dataset_path} for instruction stage...")
            if dataset_path and os.path.exists(dataset_path):
                with open(dataset_path, 'r') as f:
                    self.local_data = json.load(f)
                self.streaming = False
            else:
                print(f"Warning: PMechDB file not found at {dataset_path}. Using dummy data.")
                self.local_data = [
                    {
                        "reactants": "CC(=O)Cl.c1ccccc1", 
                        "mechanism": "Nucleophilic attack of benzene pi bond on carbonyl carbon."
                    },
                    {
                        "reactants": "C=C.BrBr", 
                        "mechanism": "Electrophilic addition of bromine across the double bond."
                    }
                ]
                self.streaming = False
        else:
            raise ValueError(f"Unknown stage: {stage}. Use 'alignment' or 'instruction'.")

    def process_item(self, item: dict) -> Optional[Tuple]:
        """Transform a raw item into (graph, text) pair."""
        try:
            if self.stage == "alignment":
                smiles = item.get('smiles') or item.get('SMILES')
                text = item.get('text') or item.get('description')
                
                if not smiles or not text:
                    return None
                
                graph = self.processor.smiles_to_graph(smiles)
                if graph is None:
                    return None
                    
                return graph, text

            elif self.stage == "instruction":
                reactants = item.get('reactants') or item.get('reactant_smiles')
                mechanism = item.get('mechanism') or item.get('mechanism_text')
                
                if not reactants or not mechanism:
                    return None
                
                graph = self.processor.smiles_to_graph(reactants)
                if graph is None:
                    return None
                
                return graph, mechanism
                
        except Exception:
            return None

    def __iter__(self) -> Iterator[Tuple]:
        if self.stage == "alignment":
            iterator = iter(self.hf_dataset)
        else:
            iterator = iter(self.local_data)

        for item in iterator:
            processed = self.process_item(item)
            if processed:
                yield processed

    def __len__(self) -> int:
        if self.streaming:
            raise NotImplementedError("Length not available for streaming dataset")
        if self.stage == "alignment":
            return len(self.hf_dataset)
        return len(self.local_data)


class LocalDataset(Dataset):
    """
    Map-style dataset loader for local files.
    
    Supports:
    1. 'alignment': Loads from pubchem-10m.txt (SMILES only)
    2. 'instruction': Loads from PMechDB CSV files
    
    Args:
        stage: Training stage ('alignment' or 'instruction')
        data_dir: Directory containing data files
        max_samples: Maximum number of samples to load
    """
    
    def __init__(
        self, 
        stage: str = "alignment", 
        data_dir: str = "data", 
        max_samples: int = 1000
    ):
        super().__init__()
        self.stage = stage
        self.processor = MoleculeProcessor()
        self.data = []
        self.max_samples = max_samples
        
        if stage == "alignment":
            self._load_alignment_data(data_dir)
        elif stage == "instruction":
            self._load_instruction_data(data_dir)
        else:
            raise ValueError(f"Unknown stage: {stage}. Use 'alignment' or 'instruction'.")
    
    def _load_alignment_data(self, data_dir: str) -> None:
        """Load alignment data from PubChem file."""
        pubchem_file = os.path.join(data_dir, "pubchem-10m.txt")
        print(f"Loading PubChem data from {pubchem_file}...")
        
        if os.path.exists(pubchem_file):
            count = 0
            with open(pubchem_file, 'r') as f:
                for line in f:
                    if count >= self.max_samples:
                        break
                    smiles = line.strip()
                    if smiles:
                        text = f"This molecule has the SMILES notation: {smiles}"
                        self.data.append((smiles, text))
                        count += 1
            print(f"Loaded {len(self.data)} molecules from PubChem.")
        else:
            print(f"Warning: {pubchem_file} not found. Using dummy data.")
            self.data = [
                ("c1ccccc1", "Benzene is an aromatic hydrocarbon."),
                ("CC(=O)O", "Acetic acid is a simple carboxylic acid.")
            ]
    
    def _load_instruction_data(self, data_dir: str) -> None:
        """Load instruction tuning data from PMechDB."""
        pmechdb_file = os.path.join(data_dir, "pmechdb_data", "manually_curated_train.csv")
        print(f"Loading PMechDB data from {pmechdb_file}...")
        
        if os.path.exists(pmechdb_file):
            count = 0
            with open(pmechdb_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if count >= self.max_samples:
                        break
                    smirks = row.get('SMIRKS and Arrow Codes', '')
                    if smirks and '>>' in smirks:
                        reactants = smirks.split('>>')[0]
                        mechanism = f"Chemical transformation following the reaction: {smirks}"
                        self.data.append((reactants, mechanism))
                        count += 1
            print(f"Loaded {len(self.data)} reactions from PMechDB.")
        else:
            print(f"Warning: {pmechdb_file} not found. Using dummy data.")
            self.data = [
                ("CC(=O)Cl.c1ccccc1", "Nucleophilic attack of benzene pi bond on carbonyl carbon."),
            ]

    def process_item(self, item: Tuple[str, str]) -> Optional[Tuple]:
        """Transform a raw item into (graph, text) pair."""
        try:
            smiles, text = item
            graph = self.processor.smiles_to_graph(smiles)
            if graph is None:
                return None
            return graph, text
        except Exception:
            return None

    def __getitem__(self, idx: int) -> Tuple:
        item = self.data[idx]
        processed = self.process_item(item)
        if processed:
            return processed
        # Return a dummy if processing fails
        return self.process_item(self.data[0])

    def __len__(self) -> int:
        return len(self.data)
