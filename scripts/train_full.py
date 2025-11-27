#!/usr/bin/env python3
"""
Full training pipeline for MechGraph with PMechDB data.
Runs all three stages with proper data.

Usage:
    python scripts/train_full.py
"""

import os
import sys
import time
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
from torch_geometric.data import Data, Batch as PyGBatch
from torch_geometric.loader import DataLoader as GraphDataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import pandas as pd
import numpy as np

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models.graph_encoder import GINEncoder, NeuroMatch
from mechgraph.models.projector import Graph2TokenProjector
from mechgraph.models.mechgraph_model import MechGraphModel
from mechgraph.data.processor import MoleculeProcessor


# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    # Model - Using Qwen2.5-7B-Instruct for better quality
    "llm_path": "models/qwen2.5-7b-instruct",
    "graph_hidden_dim": 256,
    "num_gnn_layers": 5,
    "num_query_tokens": 8,
    
    # Training - optimized for M2 Max
    "neuromatch_epochs": 30,
    "alignment_epochs": 15,
    "instruction_epochs": 10,
    
    "neuromatch_batch_size": 128,  # M2 Max can handle larger batches
    "alignment_batch_size": 4,      # Smaller for 7B model
    "instruction_batch_size": 2,    # Smaller for 7B model
    
    "neuromatch_lr": 1e-3,
    "alignment_lr": 5e-5,
    "instruction_lr": 2e-5,
    
    # Data - use more data for better results
    "max_neuromatch_samples": 10000,
    "max_alignment_samples": 5000,
    "max_instruction_samples": 2000,
    
    # Paths
    "checkpoint_dir": "checkpoints",
    "data_dir": "data",
}


# ============================================================================
# Datasets
# ============================================================================

class MoleculeDataset(Dataset):
    """Dataset of molecules for NeuroMatch training."""
    
    def __init__(self, smiles_list: List[str], processor: MoleculeProcessor):
        self.processor = processor
        self.valid_smiles = []
        self.graphs = []
        
        print(f"Processing {len(smiles_list)} molecules...")
        for smiles in tqdm(smiles_list, desc="Building dataset"):
            graph = processor.smiles_to_graph(smiles)
            if graph is not None and graph.x.shape[0] >= 3:
                self.valid_smiles.append(smiles)
                self.graphs.append(graph)
        
        print(f"Valid molecules: {len(self.valid_smiles)}")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx], self.valid_smiles[idx]


class TripletDataset(Dataset):
    """Triplet dataset for NeuroMatch contrastive learning."""
    
    def __init__(self, molecule_dataset: MoleculeDataset, processor: MoleculeProcessor):
        self.molecule_dataset = molecule_dataset
        self.processor = processor
        self.triplets = self._generate_triplets()
    
    def _generate_triplets(self) -> List[Tuple[Data, Data, Data]]:
        """Generate (query, positive, negative) triplets."""
        triplets = []
        n_molecules = len(self.molecule_dataset)
        
        print("Generating triplets...")
        for idx in tqdm(range(n_molecules), desc="Generating triplets"):
            graph, smiles = self.molecule_dataset[idx]
            
            # Generate subgraph as query
            result = self.processor.generate_subgraph(smiles)
            if result is None:
                continue
            subgraph, _ = result
            
            # Positive = original molecule (supergraph of query)
            positive = graph
            
            # Negative = random different molecule
            neg_idx = random.choice([i for i in range(n_molecules) if i != idx])
            negative, _ = self.molecule_dataset[neg_idx]
            
            triplets.append((subgraph, positive, negative))
        
        print(f"Generated {len(triplets)} triplets")
        return triplets
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx):
        # Return dictionary format to avoid tuple unpacking issues
        q, p, n = self.triplets[idx]
        return {"query": q, "positive": p, "negative": n}


def triplet_collate_fn(batch):
    """Collate triplets into batches."""
    from torch_geometric.data import Batch as GeometricBatch
    
    queries = []
    positives = []
    negatives = []
    
    for item in batch:
        # Handle both dict and tuple formats
        if isinstance(item, dict):
            queries.append(item["query"])
            positives.append(item["positive"])
            negatives.append(item["negative"])
        else:
            q, p, n = item
            queries.append(q)
            positives.append(p)
            negatives.append(n)
    
    return (
        GeometricBatch.from_data_list(queries),
        GeometricBatch.from_data_list(positives),
        GeometricBatch.from_data_list(negatives)
    )


class AlignmentDataset(Dataset):
    """Dataset for graph-text alignment."""
    
    def __init__(self, smiles_list: List[str], texts: List[str], 
                 processor: MoleculeProcessor, tokenizer, max_length: int = 128):
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        self.valid_data = []
        for smiles, text in zip(smiles_list, texts):
            graph = processor.smiles_to_graph(smiles)
            if graph is not None:
                self.valid_data.append((graph, text))
        
        print(f"Valid alignment samples: {len(self.valid_data)}")
    
    def __len__(self):
        return len(self.valid_data)
    
    def __getitem__(self, idx):
        graph, text = self.valid_data[idx]
        
        tokens = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "graph": graph,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
        }


def alignment_collate_fn(batch):
    """Collate alignment data."""
    graphs = [item["graph"] for item in batch]
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    
    return {
        "graphs": PyGBatch.from_data_list(graphs),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


class InstructionDataset(Dataset):
    """Dataset for instruction tuning on reaction mechanisms."""
    
    def __init__(self, data_path: str, processor: MoleculeProcessor, 
                 tokenizer, max_samples: int = None):
        self.processor = processor
        self.tokenizer = tokenizer
        
        # Load PMechDB data
        df = pd.read_csv(data_path)
        
        self.valid_data = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Loading instruction data"):
            if max_samples and len(self.valid_data) >= max_samples:
                break
            
            # Parse SMIRKS to get reactant SMILES
            smirks_col = row.iloc[0]  # First column has SMIRKS
            classification = row.iloc[1] if len(row) > 1 else "unknown"
            
            # Extract reactant from SMIRKS (before >>)
            if ">>" in str(smirks_col):
                parts = str(smirks_col).split(">>")
                reactant = parts[0].split()[0]  # Get first SMILES before space
                product = parts[1].split()[0] if len(parts) > 1 else ""
                
                # Clean SMILES (remove atom mapping)
                import re
                reactant_clean = re.sub(r':\d+', '', reactant)
                reactant_clean = re.sub(r'\[([A-Z][a-z]?)\]', r'\1', reactant_clean)
                
                graph = processor.smiles_to_graph(reactant_clean)
                if graph is not None:
                    # Create instruction text
                    instruction = f"Reaction type: {classification}. The mechanism involves electron transfer."
                    self.valid_data.append((graph, reactant_clean, instruction))
        
        print(f"Valid instruction samples: {len(self.valid_data)}")
    
    def __len__(self):
        return len(self.valid_data)
    
    def __getitem__(self, idx):
        graph, smiles, instruction = self.valid_data[idx]
        
        prompt = f"Describe the reaction mechanism for {smiles}:"
        full_text = f"{prompt} {instruction}"
        
        tokens = self.tokenizer(
            full_text,
            max_length=256,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Create labels (mask prompt tokens)
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = prompt_tokens["input_ids"].shape[1]
        
        labels = tokens["input_ids"].clone().squeeze(0)
        labels[:prompt_len] = -100  # Mask prompt
        
        return {
            "graph": graph,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "labels": labels
        }


def instruction_collate_fn(batch):
    """Collate instruction data."""
    graphs = [item["graph"] for item in batch]
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    
    return {
        "graphs": PyGBatch.from_data_list(graphs),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


# ============================================================================
# Training Functions
# ============================================================================

def train_neuromatch(config: Dict):
    """Stage 1: Train NeuroMatch for subgraph retrieval."""
    print("\n" + "=" * 80)
    print("🔬 Stage 1: NeuroMatch Training")
    print("=" * 80)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Initialize
    processor = MoleculeProcessor()
    
    # Load molecules from PubChem
    pubchem_path = os.path.join(config["data_dir"], "pubchem-10m.txt")
    if os.path.exists(pubchem_path):
        with open(pubchem_path, "r") as f:
            all_smiles = [line.strip() for line in f if line.strip()]
        # Sample subset
        smiles_list = random.sample(all_smiles, min(config["max_neuromatch_samples"], len(all_smiles)))
    else:
        # Fallback to PMechDB
        df = pd.read_csv(os.path.join(config["data_dir"], "pmechdb_data/combinatorial_train.csv"))
        smiles_list = []
        for idx, row in df.iterrows():
            if len(smiles_list) >= config["max_neuromatch_samples"]:
                break
            smirks = str(row.iloc[0])
            if ">>" in smirks:
                import re
                reactant = smirks.split(">>")[0].split()[0]
                reactant = re.sub(r':\d+', '', reactant)
                reactant = re.sub(r'\[([A-Z][a-z]?)\]', r'\1', reactant)
                smiles_list.append(reactant)
    
    print(f"Loaded {len(smiles_list)} SMILES")
    
    # Create datasets
    mol_dataset = MoleculeDataset(smiles_list, processor)
    triplet_dataset = TripletDataset(mol_dataset, processor)
    
    dataloader = TorchDataLoader(
        triplet_dataset,
        batch_size=config["neuromatch_batch_size"],
        shuffle=True,
        collate_fn=triplet_collate_fn,
        num_workers=0
    )
    
    # Model
    encoder = GINEncoder(
        input_dim=1,
        hidden_dim=config["graph_hidden_dim"],
        output_dim=config["graph_hidden_dim"],
        num_layers=config["num_gnn_layers"]
    ).to(device)
    
    neuromatch = NeuroMatch(encoder, margin=1.0).to(device)
    
    optimizer = torch.optim.Adam(neuromatch.parameters(), lr=config["neuromatch_lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["neuromatch_epochs"]
    )
    
    # Training loop
    best_loss = float('inf')
    
    for epoch in range(config["neuromatch_epochs"]):
        neuromatch.train()
        total_loss = 0
        total_e_pos = 0
        total_e_neg = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['neuromatch_epochs']}")
        for query_batch, pos_batch, neg_batch in pbar:
            query_batch = query_batch.to(device)
            pos_batch = pos_batch.to(device)
            neg_batch = neg_batch.to(device)
            
            optimizer.zero_grad()
            
            # Encode
            z_query = encoder(query_batch.x, query_batch.edge_index, query_batch.batch)
            z_pos = encoder(pos_batch.x, pos_batch.edge_index, pos_batch.batch)
            z_neg = encoder(neg_batch.x, neg_batch.edge_index, neg_batch.batch)
            
            # Loss
            loss, e_pos, e_neg = neuromatch.max_margin_loss(z_query, z_pos, z_neg)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(neuromatch.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_e_pos += e_pos.mean().item()
            total_e_neg += e_neg.mean().item()
            
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "E_pos": f"{e_pos.mean().item():.4f}",
                "E_neg": f"{e_neg.mean().item():.4f}"
            })
        
        scheduler.step()
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, E_pos={total_e_pos/len(dataloader):.4f}, E_neg={total_e_neg/len(dataloader):.4f}")
        
        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "encoder": encoder.state_dict(),
                "loss": best_loss,
                "graph_hidden_dim": config["graph_hidden_dim"],
                "num_gnn_layers": config["num_gnn_layers"]
            }, os.path.join(config["checkpoint_dir"], "neuromatch_best.pt"))
            print(f"  ✅ Saved best model (loss={best_loss:.4f})")
    
    return encoder


def train_alignment(config: Dict, encoder: GINEncoder = None):
    """Stage 2: Train graph-text alignment."""
    print("\n" + "=" * 80)
    print("🔬 Stage 2: Alignment Training")
    print("=" * 80)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    processor = MoleculeProcessor()
    tokenizer = AutoTokenizer.from_pretrained(config["llm_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create alignment data from PMechDB
    df = pd.read_csv(os.path.join(config["data_dir"], "pmechdb_data/manually_curated_train.csv"))
    
    smiles_list = []
    texts = []
    import re
    
    for idx, row in df.iterrows():
        if len(smiles_list) >= config["max_alignment_samples"]:
            break
        
        smirks = str(row.iloc[0])
        classification = str(row.iloc[1]) if len(row) > 1 else "unknown"
        
        if ">>" in smirks:
            reactant = smirks.split(">>")[0].split()[0]
            reactant = re.sub(r':\d+', '', reactant)
            reactant = re.sub(r'\[([A-Z][a-z]?)\]', r'\1', reactant)
            
            # Create descriptive text
            text = f"This molecule undergoes a {classification} mechanism involving electron orbital interactions."
            smiles_list.append(reactant)
            texts.append(text)
    
    print(f"Alignment samples: {len(smiles_list)}")
    
    dataset = AlignmentDataset(smiles_list, texts, processor, tokenizer)
    dataloader = TorchDataLoader(
        dataset,
        batch_size=config["alignment_batch_size"],
        shuffle=True,
        collate_fn=alignment_collate_fn,
        num_workers=0
    )
    
    # Load model
    model = MechGraphModel(
        llm_path=config["llm_path"],
        graph_hidden_dim=config["graph_hidden_dim"],
        num_gnn_layers=config["num_gnn_layers"],
        num_query_tokens=config["num_query_tokens"],
        freeze_llm=True
    ).to(device)
    
    # Load encoder weights if provided
    if encoder is not None:
        model.graph_encoder.load_state_dict(encoder.state_dict())
        print("Loaded pre-trained encoder weights")
    
    # Optimizer for encoder + projector only
    optimizer = torch.optim.AdamW(
        list(model.graph_encoder.parameters()) + list(model.projector.parameters()),
        lr=config["alignment_lr"]
    )
    
    best_loss = float('inf')
    
    for epoch in range(config["alignment_epochs"]):
        model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['alignment_epochs']}")
        for batch in pbar:
            graphs = batch["graphs"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            optimizer.zero_grad()
            
            # Forward with labels = input_ids for language modeling
            loss, logits = model(
                graph_batch=graphs,
                text_input_ids=input_ids,
                text_attention_mask=attention_mask,
                labels=input_ids
            )
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "graph_encoder": model.graph_encoder.state_dict(),
                "projector": model.projector.state_dict(),
                "loss": best_loss,
                "llm_path": config["llm_path"],
                "graph_hidden_dim": config["graph_hidden_dim"],
                "num_gnn_layers": config["num_gnn_layers"],
                "num_query_tokens": config["num_query_tokens"]
            }, os.path.join(config["checkpoint_dir"], "alignment_best.pt"))
            print(f"  ✅ Saved best model (loss={best_loss:.4f})")
    
    return model


def train_instruction(config: Dict, model: MechGraphModel = None):
    """Stage 3: Instruction tuning on mechanism prediction."""
    print("\n" + "=" * 80)
    print("🔬 Stage 3: Instruction Tuning")
    print("=" * 80)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else 
                         "cuda" if torch.cuda.is_available() else "cpu")
    
    processor = MoleculeProcessor()
    tokenizer = AutoTokenizer.from_pretrained(config["llm_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Dataset
    dataset = InstructionDataset(
        os.path.join(config["data_dir"], "pmechdb_data/manually_curated_train.csv"),
        processor, tokenizer,
        max_samples=config["max_instruction_samples"]
    )
    
    dataloader = TorchDataLoader(
        dataset,
        batch_size=config["instruction_batch_size"],
        shuffle=True,
        collate_fn=instruction_collate_fn,
        num_workers=0
    )
    
    # Load model if not provided
    if model is None:
        model = MechGraphModel(
            llm_path=config["llm_path"],
            graph_hidden_dim=config["graph_hidden_dim"],
            num_gnn_layers=config["num_gnn_layers"],
            num_query_tokens=config["num_query_tokens"],
            freeze_llm=True
        ).to(device)
        
        # Load alignment checkpoint
        ckpt_path = os.path.join(config["checkpoint_dir"], "alignment_best.pt")
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.graph_encoder.load_state_dict(checkpoint["graph_encoder"])
            model.projector.load_state_dict(checkpoint["projector"])
            print("Loaded alignment checkpoint")
    
    model = model.to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        list(model.graph_encoder.parameters()) + list(model.projector.parameters()),
        lr=config["instruction_lr"]
    )
    
    best_loss = float('inf')
    
    for epoch in range(config["instruction_epochs"]):
        model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['instruction_epochs']}")
        for batch in pbar:
            graphs = batch["graphs"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            loss, logits = model(
                graph_batch=graphs,
                text_input_ids=input_ids,
                text_attention_mask=attention_mask,
                labels=labels
            )
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "graph_encoder": model.graph_encoder.state_dict(),
                "projector": model.projector.state_dict(),
                "loss": best_loss,
                "llm_path": config["llm_path"],
                "graph_hidden_dim": config["graph_hidden_dim"],
                "num_gnn_layers": config["num_gnn_layers"],
                "num_query_tokens": config["num_query_tokens"]
            }, os.path.join(config["checkpoint_dir"], "instruction_best.pt"))
            print(f"  ✅ Saved best model (loss={best_loss:.4f})")
    
    return model


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 80)
    print("🔬 MechGraph Full Training Pipeline")
    print("=" * 80)
    
    os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)
    
    # Stage 1: NeuroMatch
    encoder = train_neuromatch(CONFIG)
    
    # Stage 2: Alignment
    model = train_alignment(CONFIG, encoder)
    
    # Stage 3: Instruction tuning
    model = train_instruction(CONFIG, model)
    
    print("\n" + "=" * 80)
    print("✅ Training Complete!")
    print("=" * 80)
    print(f"Checkpoints saved to: {CONFIG['checkpoint_dir']}/")
    print("  - neuromatch_best.pt")
    print("  - alignment_best.pt")
    print("  - instruction_best.pt")


if __name__ == "__main__":
    main()
