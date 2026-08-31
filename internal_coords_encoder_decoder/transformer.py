#!/usr/bin/env python
# coding: utf-8

"""
Main training script for encoder-decoder Z-matrix prediction model.

Usage:
    python transformer.py --zmatrix_files ic/mol3d_mil1_internal_coords.h5 \\
                          --mode smiles \\
                          --epochs 100 \\
                          --batch_size 64 \\
                          --lr 1e-4
"""

import argparse
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

import numpy as np

# Import model components
from decoder_model import EncoderDecoderTransformer
from tokenizers import SmilesTokenizer, SelfiesTokenizer, load_vocab
from dataset import H5ZMatrixDataset, collate_zmatrix_batch
from training import train_one_epoch, evaluate
from early_stopping import EarlyStoppingMonitor


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train encoder-decoder model for internal coordinate prediction"
    )

    # Data arguments
    parser.add_argument(
        '--zmatrix_files',
        type=str,
        nargs='+',
        required=True,
        help='Z-matrix HDF5 files'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['smiles', 'selfies'],
        default='smiles',
        help='Input representation mode'
    )
    parser.add_argument(
        '--vocab_file',
        type=str,
        default=None,
        help='Vocabulary file (default: mol3d_data/{mode}_vocab.json)'
    )

    # Model architecture
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    parser.add_argument('--nhead', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_encoder_layers', type=int, default=6, help='Number of encoder layers')
    parser.add_argument('--num_decoder_layers', type=int, default=6, help='Number of decoder layers')
    parser.add_argument('--dim_feedforward', type=int, default=2048, help='FFN dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--max_len', type=int, default=512, help='Maximum sequence length')

    # Coordinate ranges
    parser.add_argument('--r_min', type=float, default=0.3, help='Min bond length (Angstroms)')
    parser.add_argument('--r_max', type=float, default=5.0, help='Max bond length (Angstroms)')
    parser.add_argument('--theta_min', type=float, default=0.0, help='Min bond angle (degrees)')
    parser.add_argument('--theta_max', type=float, default=180.0, help='Max bond angle (degrees)')
    parser.add_argument('--phi_min', type=float, default=-180.0, help='Min dihedral (degrees)')
    parser.add_argument('--phi_max', type=float, default=180.0, help='Max dihedral (degrees)')

    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--bf16', action='store_true', default=True, help='Use BF16 autocast')
    parser.add_argument('--no-bf16', dest='bf16', action='store_false', help='Disable BF16')

    # Learning rate scheduler
    parser.add_argument(
        '--scheduler',
        type=str,
        choices=['none', 'onecycle', 'plateau'],
        default='onecycle',
        help='Learning rate scheduler'
    )
    parser.add_argument('--onecycle_max_lr', type=float, default=None, help='Max LR for OneCycleLR')
    parser.add_argument('--onecycle_pct_start', type=float, default=0.3, help='Percentage of cycle for warmup')

    # Early stopping
    parser.add_argument('--early_stop_patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.001, help='Min improvement')

    # Data splits
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation set ratio')

    # Output
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory')
    parser.add_argument('--save_interval', type=int, default=5, help='Save checkpoint every N epochs')

    # Resume training
    parser.add_argument('--resume_from', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--additional_epochs', type=int, default=0, help='Additional epochs when resuming')

    # System
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()

    # Set default vocab file with path fallback
    if args.vocab_file is None:
        vocab_file = f'../mol3d_data/{args.mode}_vocab.json'
        if not os.path.exists(vocab_file):
            vocab_file = f'mol3d_data/{args.mode}_vocab.json'
        args.vocab_file = vocab_file

    return args


def setup_output_dir(args) -> Path:
    """Create output directory with timestamp."""
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / f"zmatrix_{args.mode}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_config(args, output_dir: Path):
    """Save configuration to JSON."""
    config = vars(args)
    config['zmatrix_files'] = [str(f) for f in config['zmatrix_files']]
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    train_loss: float,
    val_loss: float,
    output_dir: Path,
    is_best: bool = False,
    model_config: dict = None,
    filename: str = None
):
    """Save model checkpoint.

    Args:
        filename: If set, saves to this exact filename instead of the default
                  naming scheme (best_model.pt or checkpoint_epoch_N.pt).
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'train_loss': train_loss,
        'val_loss': val_loss,
        'model_config': model_config or {},
    }

    if filename is not None:
        torch.save(checkpoint, output_dir / filename)
    elif is_best:
        torch.save(checkpoint, output_dir / 'best_model.pt')
    else:
        torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch}.pt')


def load_checkpoint(checkpoint_path: str, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler):
    """Load checkpoint and resume training."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    print(f"Resumed from epoch {checkpoint['epoch']}")
    print(f"  Train loss: {checkpoint['train_loss']:.6f}")
    print(f"  Val loss: {checkpoint['val_loss']:.6f}")

    return start_epoch


def main():
    args = parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Setup output directory
    output_dir = setup_output_dir(args)
    save_config(args, output_dir)
    print(f"Output directory: {output_dir}")

    # Load vocabulary
    print(f"\nLoading vocabulary from {args.vocab_file}")
    tokens, token_to_id, id_to_token = load_vocab(args.vocab_file)
    print(f"Vocabulary size: {len(token_to_id)}")

    # Create tokenizer
    if args.mode == 'smiles':
        tokenizer = SmilesTokenizer(args.vocab_file)
    else:
        tokenizer = SelfiesTokenizer(args.vocab_file)

    pad_idx = token_to_id['<pad>']
    bos_idx = token_to_id['<bos>']
    eos_idx = token_to_id['<eos>']

    # Load dataset
    print(f"\nLoading Z-matrix dataset...")
    dataset = H5ZMatrixDataset(
        zmatrix_files=args.zmatrix_files,
        tokenizer=tokenizer,
        mode=args.mode,
        max_len=args.max_len
    )
    print(f"Total molecules: {len(dataset)}")

    # Split dataset
    train_size = int(args.train_ratio * len(dataset))
    val_size = int(args.val_ratio * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_zmatrix_batch,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_zmatrix_batch,
        num_workers=args.num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_zmatrix_batch,
        num_workers=args.num_workers
    )

    # Build config dict to save with every checkpoint
    model_config = {
        'pad_idx': pad_idx,
        'bos_idx': bos_idx,
        'eos_idx': eos_idx,
        'd_model': args.d_model,
        'nhead': args.nhead,
        'num_encoder_layers': args.num_encoder_layers,
        'num_decoder_layers': args.num_decoder_layers,
        'dim_feedforward': args.dim_feedforward,
        'dropout': args.dropout,
        'max_len': args.max_len,
        'r_min': args.r_min,
        'r_max': args.r_max,
        'theta_min': args.theta_min,
        'theta_max': args.theta_max,
        'phi_min': args.phi_min,
        'phi_max': args.phi_max,
    }

    # Create model
    print(f"\nCreating model...")
    model = EncoderDecoderTransformer(
        vocab_size=len(token_to_id),
        pad_idx=pad_idx,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.max_len,
        r_min=args.r_min,
        r_max=args.r_max,
        theta_min=args.theta_min,
        theta_max=args.theta_max,
        phi_min=args.phi_min,
        phi_max=args.phi_max
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Create scheduler
    scheduler = None
    if args.scheduler == 'onecycle':
        max_lr = args.onecycle_max_lr if args.onecycle_max_lr else args.lr * 10
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=args.onecycle_pct_start
        )
    elif args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )

    # Early stopping
    early_stopping = EarlyStoppingMonitor(
        patience=args.early_stop_patience,
        min_delta=args.early_stop_min_delta
    )

    # Resume from checkpoint
    start_epoch = 0
    if args.resume_from:
        start_epoch = load_checkpoint(args.resume_from, model, optimizer, scheduler)

    # Adjust epochs if resuming
    if args.additional_epochs > 0:
        total_epochs = start_epoch + args.additional_epochs
    else:
        total_epochs = args.epochs

    # Training loop
    print(f"\n{'='*80}")
    print(f"Starting training from epoch {start_epoch} to {total_epochs}")
    print(f"{'='*80}\n")

    best_val_loss = float('inf')

    for epoch in range(start_epoch, total_epochs):
        epoch_start_time = time.time()

        # Train
        train_loss, train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            bf16=args.bf16,
            scheduler=scheduler if args.scheduler == 'onecycle' else None
        )

        # Validate
        val_loss, val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            device=device,
            bf16=args.bf16
        )

        # Update scheduler (plateau)
        if args.scheduler == 'plateau':
            scheduler.step(val_loss)

        # Get current LR
        current_lr = optimizer.param_groups[0]['lr']

        epoch_time = time.time() - epoch_start_time

        # Print progress
        print(f"Epoch {epoch+1:3d}/{total_epochs} | Time: {epoch_time:.1f}s | LR: {current_lr:.2e}")
        print(f"  Train Loss: {train_loss:.6f} | r: {train_metrics['mae_r']:.4f} | "
              f"θ: {train_metrics['mae_theta']:.4f} | φ: {train_metrics['mae_phi']:.4f}")
        print(f"  Val   Loss: {val_loss:.6f} | r: {val_metrics['mae_r']:.4f} | "
              f"θ: {val_metrics['mae_theta']:.4f} | φ: {val_metrics['mae_phi']:.4f}")

        # Save best model
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_loss, val_loss,
                output_dir, is_best=True, model_config=model_config
            )
            print(f"  ✓ New best model saved (val_loss: {val_loss:.6f})")

        # Save periodic checkpoint
        if (epoch + 1) % args.save_interval == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, train_loss, val_loss,
                output_dir, is_best=False, model_config=model_config
            )

        # Always overwrite last_checkpoint.pt so resume auto-detection works
        save_checkpoint(
            model, optimizer, scheduler, epoch, train_loss, val_loss,
            output_dir, filename='last_checkpoint.pt', model_config=model_config
        )

        # Early stopping check
        early_stopping.update(epoch + 1, train_loss, val_loss)
        if early_stopping.should_stop:
            print(f"\n{'='*80}")
            print(f"Early stopping triggered at epoch {epoch+1}")
            print(f"Reason: {early_stopping.stop_reason}")
            print(f"Best val loss: {best_val_loss:.6f} at epoch {early_stopping.best_epoch}")
            print(f"{'='*80}\n")
            break

        print()  # Blank line between epochs

    # Final evaluation on test set
    print(f"{'='*80}")
    print("Evaluating on test set...")
    print(f"{'='*80}\n")

    # Load best model
    checkpoint = torch.load(output_dir / 'best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_metrics = evaluate(
        model=model,
        dataloader=test_loader,
        device=device,
        bf16=args.bf16
    )

    print(f"Test Loss: {test_loss:.6f}")
    print(f"  MAE r (Å):     {test_metrics['mae_r']:.4f}")
    print(f"  MAE θ (deg):   {test_metrics['mae_theta']:.4f}")
    print(f"  MAE φ (deg):   {test_metrics['mae_phi']:.4f}")

    # Save test results
    test_results = {
        'test_loss': test_loss,
        'test_metrics': test_metrics
    }
    with open(output_dir / 'test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Training complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
