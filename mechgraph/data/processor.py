"""
SMILES to PyG Graph conversion utilities with subgraph generation.
"""

import torch
import random
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from typing import Optional, List, Tuple


class MoleculeProcessor:
    """
    Handles the conversion of SMILES strings to PyG Graph objects.
    
    This processor converts molecular SMILES notation into graph representations
    suitable for use with PyTorch Geometric GNN models.
    
    Also supports subgraph generation for NeuroMatch training.
    
    Attributes:
        allowed_atoms: Dictionary mapping element symbols to atomic numbers
        add_hydrogens: Whether to explicitly add hydrogen atoms
    """
    
    def __init__(self, add_hydrogens: bool = False):
        """
        Initialize the molecule processor.
        
        Args:
            add_hydrogens: Whether to explicitly add hydrogens (default: False for efficiency)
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
        
        if len(node_features) == 0:
            return None
            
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

        return Data(x=x, edge_index=edge_index, smiles=smiles)
    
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
    
    def generate_subgraph(
        self, 
        smiles: str, 
        min_atoms: int = 3,
        max_remove_ratio: float = 0.5
    ) -> Optional[Tuple[Data, Data]]:
        """
        Generate a subgraph from a molecule by randomly removing atoms/bonds.
        
        This creates (query, target) pairs for NeuroMatch training where
        query is a subgraph of target.
        
        Args:
            smiles: SMILES of the target molecule
            min_atoms: Minimum atoms to keep in subgraph
            max_remove_ratio: Maximum ratio of atoms to remove
            
        Returns:
            Tuple of (subgraph, target_graph) or None if failed
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        num_atoms = mol.GetNumAtoms()
        if num_atoms < min_atoms + 1:
            return None
        
        # Calculate how many atoms to remove
        max_remove = max(1, int(num_atoms * max_remove_ratio))
        num_remove = random.randint(1, min(max_remove, num_atoms - min_atoms))
        
        # Randomly select atoms to keep
        keep_indices = list(range(num_atoms))
        remove_indices = random.sample(keep_indices, num_remove)
        keep_indices = [i for i in keep_indices if i not in remove_indices]
        
        if len(keep_indices) < min_atoms:
            return None
        
        # Create subgraph molecule
        try:
            # Use RWMol for editing
            editable_mol = Chem.RWMol(mol)
            
            # Remove atoms in reverse order to maintain indices
            for idx in sorted(remove_indices, reverse=True):
                editable_mol.RemoveAtom(idx)
            
            sub_mol = editable_mol.GetMol()
            
            # Sanitize the molecule
            try:
                Chem.SanitizeMol(sub_mol)
            except:
                return None
            
            sub_smiles = Chem.MolToSmiles(sub_mol)
            if not sub_smiles:
                return None
            
            # Convert both to graphs
            subgraph = self.smiles_to_graph(sub_smiles)
            target_graph = self.smiles_to_graph(smiles)
            
            if subgraph is None or target_graph is None:
                return None
            
            return subgraph, target_graph
            
        except Exception:
            return None
    
    def generate_triplet(
        self,
        target_smiles: str,
        negative_smiles_pool: List[str],
        min_atoms: int = 3,
        max_remove_ratio: float = 0.5
    ) -> Optional[Tuple[Data, Data, Data]]:
        """
        Generate a triplet (query, positive, negative) for NeuroMatch training.
        
        - Query: Subgraph of target
        - Positive: Target molecule (supergraph of query)
        - Negative: Random molecule from pool (not a supergraph of query)
        
        Args:
            target_smiles: SMILES of target molecule
            negative_smiles_pool: Pool of SMILES for negative sampling
            min_atoms: Minimum atoms in subgraph
            max_remove_ratio: Maximum ratio of atoms to remove
            
        Returns:
            Tuple of (query_graph, positive_graph, negative_graph) or None
        """
        # Generate subgraph pair
        result = self.generate_subgraph(target_smiles, min_atoms, max_remove_ratio)
        if result is None:
            return None
        
        query_graph, positive_graph = result
        
        # Sample negative (different molecule)
        negative_smiles = random.choice(negative_smiles_pool)
        while negative_smiles == target_smiles:
            negative_smiles = random.choice(negative_smiles_pool)
        
        negative_graph = self.smiles_to_graph(negative_smiles)
        if negative_graph is None:
            return None
        
        return query_graph, positive_graph, negative_graph
