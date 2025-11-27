import torch
from rdkit import Chem
from torch_geometric.data import Data
import numpy as np

class MoleculeProcessor:
    """
    Handles the conversion of SMILES strings to PyG Graph objects.
    """
    def __init__(self):
        # Define atomic number mapping for node features
        self.allowed_atoms = {
            'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53, 'H': 1
        }

    def get_atom_features(self, atom):
        """Simple node featurization based on atomic number."""
        atomic_num = atom.GetAtomicNum()
        # In a real scenario, you would use one-hot encoding and more properties
        # (chirality, degree, hybridization, etc.)
        return [float(atomic_num)]

    def smiles_to_graph(self, smiles: str) -> Data:
        """
        Converts a SMILES string into a PyG Data object.
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        mol = Chem.AddHs(mol) # Explicitly handle hydrogens for mechanisms

        # 1. Node Features
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(self.get_atom_features(atom))
        
        x = torch.tensor(node_features, dtype=torch.float)

        # 2. Edge Connectivity (Bonds)
        edge_indices = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            # Add bidirectional edges for undirected graph representation
            edge_indices.append([i, j])
            edge_indices.append([j, i])
            
        if not edge_indices:
            # Handle single atoms/ions with no bonds
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()

        return Data(x=x, edge_index=edge_index)

# Example Usage:
# processor = MoleculeProcessor()
# graph = processor.smiles_to_graph("c1ccccc1CC(=O)Cl")
# print(graph)
# Output: Data(x=[N_atoms, F_dim], edge_index=[2, N_bonds*2])
