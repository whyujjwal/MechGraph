"""
SMILES to PyG Graph conversion utilities.
"""

import torch
from rdkit import Chem
from torch_geometric.data import Data
from typing import Optional, List


class MoleculeProcessor:
    """
    Handles the conversion of SMILES strings to PyG Graph objects.
    
    This processor converts molecular SMILES notation into graph representations
    suitable for use with PyTorch Geometric GNN models.
    
    Attributes:
        allowed_atoms: Dictionary mapping element symbols to atomic numbers
        add_hydrogens: Whether to explicitly add hydrogen atoms
    """
    
    def __init__(self, add_hydrogens: bool = True):
        """
        Initialize the molecule processor.
        
        Args:
            add_hydrogens: Whether to explicitly add hydrogens (default: True)
        """
        self.add_hydrogens = add_hydrogens
        self.allowed_atoms = {
            'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 
            'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53
        }

    def get_atom_features(self, atom) -> List[float]:
        """
        Extract features from an RDKit atom.
        
        Args:
            atom: RDKit atom object
            
        Returns:
            List of atom features (currently just atomic number)
        """
        atomic_num = atom.GetAtomicNum()
        # In a production scenario, you could add more features:
        # - One-hot encoding of element
        # - Chirality
        # - Formal charge
        # - Hybridization
        # - Aromaticity
        # - Number of hydrogens
        return [float(atomic_num)]

    def smiles_to_graph(self, smiles: str) -> Optional[Data]:
        """
        Convert a SMILES string into a PyG Data object.
        
        Args:
            smiles: SMILES notation of the molecule
            
        Returns:
            PyG Data object with node features (x) and edge connectivity (edge_index),
            or None if the SMILES cannot be parsed
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        if self.add_hydrogens:
            mol = Chem.AddHs(mol)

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
    
    def batch_smiles_to_graphs(self, smiles_list: List[str]) -> List[Data]:
        """
        Convert multiple SMILES strings to graphs.
        
        Args:
            smiles_list: List of SMILES strings
            
        Returns:
            List of PyG Data objects (invalid SMILES are filtered out)
        """
        graphs = []
        for smiles in smiles_list:
            graph = self.smiles_to_graph(smiles)
            if graph is not None:
                graphs.append(graph)
        return graphs
