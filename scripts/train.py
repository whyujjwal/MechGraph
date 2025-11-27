#!/usr/bin/env python3
"""
Training script for MechGraph model.

Three-stage training pipeline:
1. Stage 1 (neuromatch): Train GIN encoder for subgraph retrieval with order embeddings
2. Stage 2 (alignment): Align graph embeddings with LLM token space
3. Stage 3 (instruction): Fine-tune on reaction mechanism prediction

Usage:
    # Stage 1: NeuroMatch pre-training
    python scripts/train.py --stage neuromatch --epochs 10 --batch_size 32
    
    # Stage 2: Alignment training
    python scripts/train.py --stage alignment --epochs 3 --neuromatch_ckpt checkpoints/neuromatch_best.pt
    
    # Stage 3: Instruction tuning
    python scripts/train.py --stage instruction --epochs 5 --alignment_ckpt checkpoints/alignment_best.pt
"""

import argparse
import sys
import os
import time
from pathlib import Path
from datetime import datetime

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader as GraphDataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from mechgraph.models import MechGraphModel, GINEncoder, NeuroMatch
from mechgraph.data import LocalDataset, TripletDataset, triplet_collate_fn


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train MechGraph model")
    parser.add_argument(
        "--stage", 
        type=str, 
        default="alignment",
        choices=["neuromatch", "alignment", "instruction"],
        help="Training stage: neuromatch, alignment, or instruction"
    )
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="data",
        help="Directory containing data files"
    )
    parser.add_argument(
        "--llm_path", 
        type=str, 
        default="microsoft/phi-2",
        help="Path or name of the LLM to use"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=4,
        help="Batch size for training"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=5e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_samples", 
        type=int, 
        default=500,
        help="Maximum samples to load"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--graph_hidden_dim",
        type=int,
        default=256,
        help="Hidden dimension for graph encoder"
    )
    parser.add_argument(
        "--num_gnn_layers",
        type=int,
        default=5,
        help="Number of GNN layers"
    )
    parser.add_argument(
        "--num_query_tokens",
        type=int,
        default=8,
        help="Number of graph tokens for LLM"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="Margin for NeuroMatch max-margin loss"
    )
    parser.add_argument(
        "--neuromatch_ckpt",
        type=str,
        default=None,
        help="Path to NeuroMatch checkpoint (for alignment stage)"
    )
    parser.add_argument(
        "--alignment_ckpt",
        type=str,
        default=None,
        help="Path to alignment checkpoint (for instruction stage)"
    )
    parser.add_argument(
        "--log_file",
        type=str,
        default="training.log",
        help="Path to training log file"
    )
    parser.add_argument(
        "--use_cross_attention",
        action="store_true",
        default=True,
        help="Use Graph2Token cross-attention projector"
    )
    return parser.parse_args()


def custom_collate(batch):
    """Custom collate function for graph-text pairs."""
    from torch_geometric.data import Batch
    graphs = [item[0] for item in batch]
    texts = [item[1] for item in batch]
    graph_batch = Batch.from_data_list(graphs)
    return graph_batch, texts


def train_neuromatch(args, device, log):
    """
    Stage 1: Train NeuroMatch for subgraph retrieval.
    
    Uses max-margin order embedding loss on triplets (query, positive, negative).
    """
    log("=" * 60)
    log("Stage 1: NeuroMatch Pre-training")
    log("=" * 60)
    
    # Create dataset
    dataset = TripletDataset(
        data_dir=args.data_dir,
        max_samples=args.max_samples,
        min_atoms=3,
        max_remove_ratio=0.5
    )
    
    dataloader = GraphDataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=triplet_collate_fn
    )
    
    log(f"Dataset size: {len(dataset)} triplets")
    
    # Initialize encoder and NeuroMatch
    encoder = GINEncoder(
        input_dim=1,
        hidden_dim=args.graph_hidden_dim,
        output_dim=args.graph_hidden_dim,
        num_layers=args.num_gnn_layers,
        dropout=0.1
    ).to(device)
    
    neuromatch = NeuroMatch(encoder, margin=args.margin).to(device)
    
    # Count parameters
    trainable_params = sum(p.numel() for p in neuromatch.parameters() if p.requires_grad)
    log(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = AdamW(neuromatch.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(dataloader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    
    # Training loop
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    best_loss = float('inf')
    training_start = time.time()
    global_step = 0
    
    neuromatch.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        epoch_e_pos = 0.0
        epoch_e_neg = 0.0
        num_batches = 0
        epoch_start = time.time()
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            leave=True
        )
        
        for query_batch, positive_batch, negative_batch in progress_bar:
            query_batch = query_batch.to(device)
            positive_batch = positive_batch.to(device)
            negative_batch = negative_batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            loss, z_q, z_pos, z_neg = neuromatch(
                query_batch, positive_batch, negative_batch
            )
            
            # Compute energies for logging
            with torch.no_grad():
                e_pos = neuromatch.energy(z_q, z_pos).mean().item()
                e_neg = neuromatch.energy(z_q, z_neg).mean().item()
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(neuromatch.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            epoch_e_pos += e_pos
            epoch_e_neg += e_neg
            num_batches += 1
            global_step += 1
            
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "E_pos": f"{e_pos:.4f}",
                "E_neg": f"{e_neg:.4f}"
            })
            
            if global_step % 10 == 0:
                log(f"Step {global_step}, Loss: {loss.item():.6f}, E_pos: {e_pos:.4f}, E_neg: {e_neg:.4f}")
        
        # Epoch summary
        avg_loss = epoch_loss / max(num_batches, 1)
        avg_e_pos = epoch_e_pos / max(num_batches, 1)
        avg_e_neg = epoch_e_neg / max(num_batches, 1)
        epoch_time = time.time() - epoch_start
        
        log(f"\nEpoch {epoch + 1} completed in {epoch_time:.1f}s")
        log(f"Average loss: {avg_loss:.6f}, E_pos: {avg_e_pos:.4f}, E_neg: {avg_e_neg:.4f}")
        
        # Save checkpoint
        checkpoint_path = output_dir / f"neuromatch_epoch_{epoch + 1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'global_step': global_step,
            'encoder': encoder.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'loss': avg_loss,
            'graph_hidden_dim': args.graph_hidden_dim,
            'num_gnn_layers': args.num_gnn_layers,
        }, checkpoint_path)
        log(f"Checkpoint saved to {checkpoint_path}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = output_dir / "neuromatch_best.pt"
            torch.save({
                'epoch': epoch + 1,
                'encoder': encoder.state_dict(),
                'loss': avg_loss,
                'graph_hidden_dim': args.graph_hidden_dim,
                'num_gnn_layers': args.num_gnn_layers,
            }, best_path)
            log(f"New best model saved! Loss: {best_loss:.6f}")
        
        log("=" * 60)
    
    total_time = time.time() - training_start
    log(f"\nNeuroMatch training complete!")
    log(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    log(f"Best loss: {best_loss:.6f}")
    
    return encoder


def train_alignment(args, device, log):
    """
    Stage 2: Alignment training.
    
    Aligns graph embeddings with LLM token space using graph-text pairs.
    """
    log("=" * 60)
    log("Stage 2: Alignment Training")
    log("=" * 60)
    
    # Initialize tokenizer
    log(f"Loading tokenizer from {args.llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load dataset
    dataset = LocalDataset(
        stage="alignment",
        data_dir=args.data_dir,
        max_samples=args.max_samples
    )
    log(f"Dataset size: {len(dataset)} samples")
    
    dataloader = GraphDataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=custom_collate
    )
    
    # Initialize model
    log("Initializing MechGraph model...")
    model = MechGraphModel(
        llm_path=args.llm_path,
        freeze_llm=True,
        node_feature_dim=1,
        graph_hidden_dim=args.graph_hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        num_query_tokens=args.num_query_tokens,
        use_cross_attention=args.use_cross_attention
    ).to(device)
    
    # Load NeuroMatch checkpoint if provided
    if args.neuromatch_ckpt and os.path.exists(args.neuromatch_ckpt):
        log(f"Loading NeuroMatch checkpoint from {args.neuromatch_ckpt}")
        ckpt = torch.load(args.neuromatch_ckpt, map_location=device)
        model.graph_encoder.load_state_dict(ckpt['encoder'])
        log("GIN encoder loaded from NeuroMatch checkpoint")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # Optimizer (only train encoder + projector)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=0.01
    )
    
    total_steps = len(dataloader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    
    # Training loop
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    best_loss = float('inf')
    training_start = time.time()
    global_step = 0
    
    model.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        num_batches = 0
        epoch_start = time.time()
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            leave=True
        )
        
        for batch_data in progress_bar:
            graph_batch, text_batch = batch_data
            graph_batch = graph_batch.to(device)
            
            # Prepare prompts
            prompts = []
            for text in text_batch:
                prompt = f"<|molecule|> Molecule Analysis:\n{text}"
                prompts.append(prompt)
            
            # Tokenize
            text_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256
            ).to(device)
            
            labels = text_inputs.input_ids.clone()
            
            # Forward pass
            optimizer.zero_grad()
            
            try:
                loss, logits = model(
                    graph_batch=graph_batch,
                    text_input_ids=text_inputs.input_ids,
                    text_attention_mask=text_inputs.attention_mask,
                    labels=labels
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                current_lr = scheduler.get_last_lr()[0]
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{current_lr:.2e}"
                })
                
                if global_step % 10 == 0:
                    log(f"Step {global_step}, Loss: {loss.item():.6f}, LR: {current_lr:.2e}")
                    
            except RuntimeError as e:
                log(f"Error at batch: {e}")
                continue
        
        # Epoch summary
        avg_loss = epoch_loss / max(num_batches, 1)
        epoch_time = time.time() - epoch_start
        log(f"\nEpoch {epoch + 1} completed in {epoch_time:.1f}s")
        log(f"Average loss: {avg_loss:.6f}")
        
        # Save checkpoint
        checkpoint_path = output_dir / f"alignment_epoch_{epoch + 1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'global_step': global_step,
            'graph_encoder': model.graph_encoder.state_dict(),
            'projector': model.projector.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'loss': avg_loss,
            'llm_path': args.llm_path,
            'graph_hidden_dim': args.graph_hidden_dim,
            'num_gnn_layers': args.num_gnn_layers,
            'num_query_tokens': args.num_query_tokens,
        }, checkpoint_path)
        log(f"Checkpoint saved to {checkpoint_path}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = output_dir / "alignment_best.pt"
            torch.save({
                'epoch': epoch + 1,
                'graph_encoder': model.graph_encoder.state_dict(),
                'projector': model.projector.state_dict(),
                'loss': avg_loss,
                'llm_path': args.llm_path,
                'graph_hidden_dim': args.graph_hidden_dim,
                'num_gnn_layers': args.num_gnn_layers,
                'num_query_tokens': args.num_query_tokens,
            }, best_path)
            log(f"New best model saved! Loss: {best_loss:.6f}")
        
        log("=" * 60)
    
    total_time = time.time() - training_start
    log(f"\nAlignment training complete!")
    log(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    log(f"Best loss: {best_loss:.6f}")
    
    return model


def train_instruction(args, device, log):
    """
    Stage 3: Instruction tuning.
    
    Fine-tunes on reaction mechanism prediction task.
    """
    log("=" * 60)
    log("Stage 3: Instruction Tuning")
    log("=" * 60)
    
    # Initialize tokenizer
    log(f"Loading tokenizer from {args.llm_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load dataset
    dataset = LocalDataset(
        stage="instruction",
        data_dir=args.data_dir,
        max_samples=args.max_samples
    )
    log(f"Dataset size: {len(dataset)} samples")
    
    dataloader = GraphDataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=custom_collate
    )
    
    # Initialize model
    log("Initializing MechGraph model...")
    model = MechGraphModel(
        llm_path=args.llm_path,
        freeze_llm=True,
        node_feature_dim=1,
        graph_hidden_dim=args.graph_hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        num_query_tokens=args.num_query_tokens,
        use_cross_attention=args.use_cross_attention
    ).to(device)
    
    # Load alignment checkpoint if provided
    if args.alignment_ckpt and os.path.exists(args.alignment_ckpt):
        log(f"Loading alignment checkpoint from {args.alignment_ckpt}")
        ckpt = torch.load(args.alignment_ckpt, map_location=device)
        model.graph_encoder.load_state_dict(ckpt['graph_encoder'])
        model.projector.load_state_dict(ckpt['projector'])
        log("Encoder and projector loaded from alignment checkpoint")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    log(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # Optimizer
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate * 0.5,  # Lower LR for fine-tuning
        weight_decay=0.01
    )
    
    total_steps = len(dataloader) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-7)
    
    # Training loop
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    best_loss = float('inf')
    training_start = time.time()
    global_step = 0
    
    model.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        num_batches = 0
        epoch_start = time.time()
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            leave=True
        )
        
        for batch_data in progress_bar:
            graph_batch, text_batch = batch_data
            graph_batch = graph_batch.to(device)
            
            # Prepare instruction prompts
            prompts = []
            for text in text_batch:
                prompt = f"<|molecule|> Reaction Mechanism Prediction:\nPredict the mechanism for this reaction:\n{text}"
                prompts.append(prompt)
            
            # Tokenize
            text_inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)
            
            labels = text_inputs.input_ids.clone()
            
            # Forward pass
            optimizer.zero_grad()
            
            try:
                loss, logits = model(
                    graph_batch=graph_batch,
                    text_input_ids=text_inputs.input_ids,
                    text_attention_mask=text_inputs.attention_mask,
                    labels=labels
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                current_lr = scheduler.get_last_lr()[0]
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{current_lr:.2e}"
                })
                
                if global_step % 10 == 0:
                    log(f"Step {global_step}, Loss: {loss.item():.6f}, LR: {current_lr:.2e}")
                    
            except RuntimeError as e:
                log(f"Error at batch: {e}")
                continue
        
        # Epoch summary
        avg_loss = epoch_loss / max(num_batches, 1)
        epoch_time = time.time() - epoch_start
        log(f"\nEpoch {epoch + 1} completed in {epoch_time:.1f}s")
        log(f"Average loss: {avg_loss:.6f}")
        
        # Save checkpoint
        checkpoint_path = output_dir / f"instruction_epoch_{epoch + 1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'global_step': global_step,
            'graph_encoder': model.graph_encoder.state_dict(),
            'projector': model.projector.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'loss': avg_loss,
            'llm_path': args.llm_path,
            'graph_hidden_dim': args.graph_hidden_dim,
            'num_gnn_layers': args.num_gnn_layers,
            'num_query_tokens': args.num_query_tokens,
        }, checkpoint_path)
        log(f"Checkpoint saved to {checkpoint_path}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = output_dir / "mechgraph_final.pt"
            torch.save({
                'epoch': epoch + 1,
                'graph_encoder': model.graph_encoder.state_dict(),
                'projector': model.projector.state_dict(),
                'loss': avg_loss,
                'llm_path': args.llm_path,
                'graph_hidden_dim': args.graph_hidden_dim,
                'num_gnn_layers': args.num_gnn_layers,
                'num_query_tokens': args.num_query_tokens,
            }, best_path)
            log(f"New best model saved! Loss: {best_loss:.6f}")
        
        log("=" * 60)
    
    total_time = time.time() - training_start
    log(f"\nInstruction tuning complete!")
    log(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    log(f"Best loss: {best_loss:.6f}")
    
    return model


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    # Setup logging
    log_file = open(args.log_file, "w")
    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()
    
    log(f"=" * 60)
    log(f"MechGraph Training - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"=" * 60)
    log(f"Device: {device}")
    log(f"Stage: {args.stage}")
    log(f"LLM: {args.llm_path}")
    log(f"Epochs: {args.epochs}")
    log(f"Batch size: {args.batch_size}")
    log(f"Learning rate: {args.learning_rate}")
    log(f"Max samples: {args.max_samples}")
    log(f"Graph hidden dim: {args.graph_hidden_dim}")
    log(f"GNN layers: {args.num_gnn_layers}")
    log(f"Query tokens: {args.num_query_tokens}")
    log(f"=" * 60)
    
    # Run appropriate training stage
    if args.stage == "neuromatch":
        train_neuromatch(args, device, log)
    elif args.stage == "alignment":
        train_alignment(args, device, log)
    elif args.stage == "instruction":
        train_instruction(args, device, log)
    else:
        raise ValueError(f"Unknown stage: {args.stage}")
    
    log_file.close()


if __name__ == "__main__":
    main()
