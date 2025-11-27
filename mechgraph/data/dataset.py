"""
Dataset classes for MechGraph training.

Supports three training modes:
1. NeuroMatch (triplet learning for subgraph retrieval)
2. Alignment (graph-text pairs)
3. Instruction tuning (reaction mechanism prediction)
"""

import os
import csv
import json
import random
from typing import Optional, Tuple, Iterator, List

import torch
from torch.utils.data import IterableDataset, Dataset
from torch_geometric.data import Data, Batch

from mechgraph.data.processor import MoleculeProcessor


class TripletDataset(Dataset):
    """
    Dataset for NeuroMatch training with triplets (query, positive, negative).
    
    Query is a subgraph of Positive (target).
    Negative is a random different molecule.
    
    Args:
        data_dir: Directory containing SMILES data
        max_samples: Maximum number of triplets to generate
        min_atoms: Minimum atoms in subgraph
        max_remove_ratio: Maximum ratio of atoms to remove from target
    """
    
    def __init__(
        self,
        data_dir: str = "data",
        max_samples: int = 10000,
        min_atoms: int = 3,
        max_remove_ratio: float = 0.5
    ):
        super().__init__()
        self.processor = MoleculeProcessor(add_hydrogens=False)
        self.min_atoms = min_atoms
        self.max_remove_ratio = max_remove_ratio
        
        # Load SMILES from pubchem file
        self.smiles_list = []
        pubchem_file = os.path.join(data_dir, "pubchem-10m.txt")
        
        print(f"Loading SMILES from {pubchem_file}...")
        if os.path.exists(pubchem_file):
            with open(pubchem_file, 'r') as f:
                for i, line in enumerate(f):
                    if i >= max_samples * 2:  # Load extra for variety
                        break
                    smiles = line.strip()
                    if smiles and len(smiles) > 5:  # Filter very short SMILES
                        self.smiles_list.append(smiles)
        else:
            print(f"Warning: {pubchem_file} not found. Using dummy data.")
            self.smiles_list = [
                "c1ccccc1",  # Benzene
                "CC(=O)O",   # Acetic acid
                "CCO",       # Ethanol
                "CCCC",      # Butane
                "c1ccc2ccccc2c1",  # Naphthalene
            ]
        
        print(f"Loaded {len(self.smiles_list)} SMILES strings")
        self.max_samples = min(max_samples, len(self.smiles_list))
        
        # Pre-generate triplets
        self.triplets = []
        self._generate_triplets()
    
    def _generate_triplets(self):
        """Generate triplets from SMILES list."""
        print("Generating triplets for NeuroMatch training...")
        
        attempts = 0
        max_attempts = self.max_samples * 5
        
        while len(self.triplets) < self.max_samples and attempts < max_attempts:
            attempts += 1
            
            # Random target molecule
            target_smiles = random.choice(self.smiles_list)
            
            # Generate triplet
            result = self.processor.generate_triplet(
                target_smiles,
                self.smiles_list,
                self.min_atoms,
                self.max_remove_ratio
            )
            
            if result is not None:
                self.triplets.append(result)
        
        print(f"Generated {len(self.triplets)} triplets")
    
    def __len__(self) -> int:
        return len(self.triplets)
    
    def __getitem__(self, idx: int) -> Tuple[Data, Data, Data]:
        return self.triplets[idx]


def triplet_collate_fn(batch: List[Tuple[Data, Data, Data]]):
    """Collate function for triplet batches."""
    queries = [item[0] for item in batch]
    positives = [item[1] for item in batch]
    negatives = [item[2] for item in batch]
    
    query_batch = Batch.from_data_list(queries)
    positive_batch = Batch.from_data_list(positives)
    negative_batch = Batch.from_data_list(negatives)
    
    return query_batch, positive_batch, negative_batch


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
                from datasets import load_dataset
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
