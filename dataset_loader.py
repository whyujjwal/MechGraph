import torch
from torch.utils.data import IterableDataset, Dataset
from datasets import load_dataset
import json
import os
from data_processor import MoleculeProcessor

class MechGraphDataset(IterableDataset):
    """
    Dataset loader for MechGraph training.
    Supports two stages:
    1. 'alignment': Loads molecule-description pairs (e.g., from PubChem).
    2. 'instruction': Loads reaction-mechanism pairs (e.g., from PMechDB).
    """
    def __init__(self, stage="alignment", dataset_name="pubchem_10m", dataset_path=None, split="train", streaming=True):
        super().__init__()
        self.stage = stage
        self.processor = MoleculeProcessor()
        self.streaming = streaming
        self.dataset_iterator = None
        
        if stage == "alignment":
            print(f"Loading {dataset_name} for alignment stage...")
            try:
                # Try to load from Hugging Face
                # Note: 'pubchem_10m' is a placeholder. Users might need to specify the exact path like 'Sleipnir/pubchem_10m'
                # or use a local script. We default to a safe fallback if it fails.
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
                # Assuming PMechDB is provided as a JSON list of objects
                with open(dataset_path, 'r') as f:
                    self.local_data = json.load(f)
                self.streaming = False
            else:
                print(f"Warning: PMechDB file not found at {dataset_path}. Using dummy data.")
                self.local_data = [
                    {
                        "reactants": "CC(=O)Cl.c1ccccc1", 
                        "mechanism": "Nucleophilic attack of benzene pi bond on carbonyl carbon followed by restoration of aromaticity."
                    },
                    {
                        "reactants": "C=C.BrBr", 
                        "mechanism": "Electrophilic addition of bromine across the double bond forming a bromonium ion intermediate."
                    }
                ]
                self.streaming = False

    def process_item(self, item):
        """
        Transforms a raw item into (graph, text) pair.
        """
        try:
            if self.stage == "alignment":
                # Expects keys: 'smiles', 'text'
                smiles = item.get('smiles') or item.get('SMILES')
                text = item.get('text') or item.get('description')
                
                if not smiles or not text:
                    return None
                
                graph = self.processor.smiles_to_graph(smiles)
                if graph is None:
                    return None
                    
                return graph, text

            elif self.stage == "instruction":
                # Expects keys: 'reactants', 'mechanism' (or similar)
                # PMechDB might have 'rxn_smiles' or separate reactant/product fields
                reactants = item.get('reactants') or item.get('reactant_smiles')
                mechanism = item.get('mechanism') or item.get('mechanism_text')
                
                if not reactants or not mechanism:
                    return None
                
                graph = self.processor.smiles_to_graph(reactants)
                if graph is None:
                    return None
                
                return graph, mechanism
                
        except Exception as e:
            # print(f"Error processing item: {e}")
            return None

    def __iter__(self):
        if self.stage == "alignment":
            iterator = iter(self.hf_dataset)
        else:
            iterator = iter(self.local_data)

        for item in iterator:
            processed = self.process_item(item)
            if processed:
                yield processed

    def __len__(self):
        if self.streaming:
            raise NotImplementedError("Length not available for streaming dataset")
        if self.stage == "alignment":
            return len(self.hf_dataset)
        return len(self.local_data)
