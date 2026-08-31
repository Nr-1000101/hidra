#!/usr/bin/env python
# coding: utf-8

"""
Training and evaluation loops for encoder-decoder Z-matrix prediction.

Handles teacher forcing, position-based masking, and coordinate reconstruction metrics.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_position_mask(n_atoms_batch: torch.Tensor, max_atoms: int, device: torch.device) -> torch.Tensor:
    """Compute position-based validity mask for Z-matrix coordinates.

    Z-matrix validity depends on atom position:
        - Atom 0 (BOS): No coordinates (all zeros)
        - Atom 1: Only r valid
        - Atom 2: r, theta valid
        - Atom 3+: r, theta, phi all valid

    Args:
        n_atoms_batch: Number of atoms per molecule (batch_size,)
        max_atoms: Maximum sequence length
        device: Device for tensor

    Returns:
        Validity mask (batch_size, max_atoms, 3) - True = valid coordinate
    """
    batch_size = len(n_atoms_batch)
    mask = torch.zeros(batch_size, max_atoms, 3, dtype=torch.bool, device=device)

    for i, n_atoms in enumerate(n_atoms_batch):
        n_atoms = int(n_atoms.item())
        if n_atoms >= 2:
            mask[i, 1:n_atoms, 0] = True  # r valid for atoms 1+
        if n_atoms >= 3:
            mask[i, 2:n_atoms, 1] = True  # theta valid for atoms 2+
        if n_atoms >= 4:
            mask[i, 3:n_atoms, 2] = True  # phi valid for atoms 3+

    return mask


def compute_zmatrix_loss(
    predictions: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    validity_mask: torch.Tensor,
    circular_phi: bool = True
) -> Dict[str, torch.Tensor]:
    """Compute MSE loss for Z-matrix coordinates with position masking.

    Args:
        predictions: Dictionary with 'r', 'theta', 'phi' (batch_size, seq_len)
        targets: Target coordinates (batch_size, seq_len, 3)
        validity_mask: Position validity mask (batch_size, seq_len, 3)
        circular_phi: Use circular loss for dihedral angles

    Returns:
        Dictionary with:
            - 'loss': Total loss (scalar)
            - 'loss_r': Bond length loss
            - 'loss_theta': Bond angle loss
            - 'loss_phi': Dihedral angle loss
            - 'mae_r': Bond length MAE
            - 'mae_theta': Bond angle MAE
            - 'mae_phi': Dihedral angle MAE
    """
    batch_size, seq_len = predictions['r'].shape

    # Extract targets
    target_r = targets[:, :, 0]  # (batch_size, seq_len)
    target_theta = targets[:, :, 1]
    target_phi = targets[:, :, 2]

    # Extract predictions
    pred_r = predictions['r']
    pred_theta = predictions['theta']
    pred_phi = predictions['phi']

    # Extract validity masks
    mask_r = validity_mask[:, :, 0]  # (batch_size, seq_len)
    mask_theta = validity_mask[:, :, 1]
    mask_phi = validity_mask[:, :, 2]

    # Compute masked MSE for r and theta.
    # theta is converted to radians before MSE so its scale (~0.01–0.3 rad²) is
    # comparable to loss_r (~0.01–0.5 Å²) and loss_phi (~0–4 on unit circle).
    # Without this, MSE in degrees² (~50–300) dominates by 100×, starving phi
    # of gradient signal and causing the ±180° dihedral prediction to fail.
    loss_r = torch.sum(((pred_r - target_r) ** 2) * mask_r) / (mask_r.sum() + 1e-8)
    target_theta_rad = torch.deg2rad(target_theta)
    pred_theta_rad = torch.deg2rad(pred_theta)
    loss_theta = torch.sum(((pred_theta_rad - target_theta_rad) ** 2) * mask_theta) / (mask_theta.sum() + 1e-8)

    # MAE kept in degrees for human-readable monitoring
    mae_r = torch.sum(torch.abs(pred_r - target_r) * mask_r) / (mask_r.sum() + 1e-8)
    mae_theta = torch.sum(torch.abs(pred_theta - target_theta) * mask_theta) / (mask_theta.sum() + 1e-8)

    # Dihedral loss: MSE on sin and cos components.
    # This is geometrically correct — sin/cos live on the unit circle, so MSE
    # naturally handles the wraparound at ±180° without any explicit wrapping.
    # The circular_phi flag is kept for API compatibility but is no longer used
    # to switch between modes; sin/cos MSE is always applied.
    target_phi_rad = torch.deg2rad(target_phi)
    sin_target = torch.sin(target_phi_rad)
    cos_target = torch.cos(target_phi_rad)

    sin_pred = predictions['sin_phi']
    cos_pred = predictions['cos_phi']

    loss_phi = (
        torch.sum(((sin_pred - sin_target) ** 2) * mask_phi) +
        torch.sum(((cos_pred - cos_target) ** 2) * mask_phi)
    ) / (mask_phi.sum() + 1e-8)

    # MAE in degrees (using atan2 reconstruction, then circular wrap for display).
    # torch.fmod has C semantics (sign follows dividend), which gives wrong results
    # for negative differences (e.g. fmod(-20, 360) = -20, not 340).
    # Python/torch.remainder always returns non-negative for positive divisor.
    pred_phi_rad = torch.atan2(sin_pred, cos_pred)
    diff_deg = torch.rad2deg(pred_phi_rad) - target_phi
    diff_deg = (diff_deg + 180.0) % 360.0 - 180.0
    mae_phi = torch.sum(torch.abs(diff_deg) * mask_phi) / (mask_phi.sum() + 1e-8)

    # Total loss (equal weighting for now)
    total_loss = loss_r + loss_theta + loss_phi

    return {
        'loss': total_loss,
        'loss_r': loss_r.item(),
        'loss_theta': loss_theta.item(),
        'loss_phi': loss_phi.item(),
        'mae_r': mae_r.item(),
        'mae_theta': mae_theta.item(),
        'mae_phi': mae_phi.item(),
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    bf16: bool = True,
    scheduler = None,
) -> Tuple[float, Dict[str, float]]:
    """Train encoder-decoder for one epoch with teacher forcing.

    Args:
        model: EncoderDecoderTransformer model
        dataloader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        bf16: Whether to use bfloat16 autocast
        scheduler: Optional LR scheduler (OneCycleLR steps per batch)

    Returns:
        Tuple of (average_loss, metrics_dict)
    """
    model.train()

    epoch_loss = 0.0
    epoch_metrics = {
        'loss_r': 0.0,
        'loss_theta': 0.0,
        'loss_phi': 0.0,
        'mae_r': 0.0,
        'mae_theta': 0.0,
        'mae_phi': 0.0,
    }
    n_batches = 0

    for batch in dataloader:
        src_tokens = batch['src_tokens'].to(device)
        src_mask = batch['src_mask'].to(device)
        tgt_coords = batch['tgt_coords'].to(device)
        tgt_mask = batch['tgt_mask'].to(device)
        n_atoms = batch['n_atoms']

        batch_size, max_atoms, _ = tgt_coords.shape

        # Right-shifted teacher forcing:
        #   decoder input  = tgt_coords[:, :-1, :]  (BOS .. atom_{n-2})
        #   decoder target = tgt_coords[:, 1:, :]   (atom_1 .. atom_{n-1})
        # This ensures output[t] is computed only from positions 0..t-1 relative
        # to the target, matching autoregressive inference where output[t] predicts
        # the next unseen atom.
        decoder_input  = tgt_coords[:, :-1, :]   # (batch, max_atoms-1, 3)
        decoder_target = tgt_coords[:, 1:, :]    # (batch, max_atoms-1, 3)
        tgt_input_mask = tgt_mask[:, :-1]        # padding mask for decoder input

        # Validity mask for decoder_target: position j of target = atom j+1 of original.
        # Shift the full mask left by one (drop the BOS row at position 0).
        full_validity_mask = compute_position_mask(n_atoms, max_atoms, device)
        validity_mask = full_validity_mask[:, 1:, :]   # (batch, max_atoms-1, 3)

        optimizer.zero_grad()

        # Forward pass with teacher forcing
        if bf16:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                predictions = model(
                    src_tokens=src_tokens,
                    tgt_coords=decoder_input,
                    src_padding_mask=src_mask,
                    tgt_padding_mask=tgt_input_mask
                )

                # Compute loss
                loss_dict = compute_zmatrix_loss(predictions, decoder_target, validity_mask)
                loss = loss_dict['loss']
        else:
            predictions = model(
                src_tokens=src_tokens,
                tgt_coords=decoder_input,
                src_padding_mask=src_mask,
                tgt_padding_mask=tgt_input_mask
            )

            loss_dict = compute_zmatrix_loss(predictions, decoder_target, validity_mask)
            loss = loss_dict['loss']

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        # Accumulate metrics
        epoch_loss += loss.item()
        for key in epoch_metrics:
            epoch_metrics[key] += loss_dict[key]
        n_batches += 1

    # Average metrics
    avg_loss = epoch_loss / n_batches
    for key in epoch_metrics:
        epoch_metrics[key] /= n_batches

    return avg_loss, epoch_metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    bf16: bool = True
) -> Tuple[float, Dict[str, float]]:
    """Evaluate encoder-decoder model.

    Args:
        model: EncoderDecoderTransformer model
        dataloader: Evaluation data loader
        device: Device to evaluate on
        bf16: Whether to use bfloat16 autocast

    Returns:
        Tuple of (average_loss, metrics_dict)
    """
    model.eval()

    epoch_loss = 0.0
    epoch_metrics = {
        'loss_r': 0.0,
        'loss_theta': 0.0,
        'loss_phi': 0.0,
        'mae_r': 0.0,
        'mae_theta': 0.0,
        'mae_phi': 0.0,
    }
    n_batches = 0

    for batch in dataloader:
        src_tokens = batch['src_tokens'].to(device)
        src_mask = batch['src_mask'].to(device)
        tgt_coords = batch['tgt_coords'].to(device)
        tgt_mask = batch['tgt_mask'].to(device)
        n_atoms = batch['n_atoms']

        batch_size, max_atoms, _ = tgt_coords.shape

        # Right-shifted teacher forcing (same as train_one_epoch)
        decoder_input  = tgt_coords[:, :-1, :]
        decoder_target = tgt_coords[:, 1:, :]
        tgt_input_mask = tgt_mask[:, :-1]

        full_validity_mask = compute_position_mask(n_atoms, max_atoms, device)
        validity_mask = full_validity_mask[:, 1:, :]

        # Forward pass
        if bf16:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                predictions = model(
                    src_tokens=src_tokens,
                    tgt_coords=decoder_input,
                    src_padding_mask=src_mask,
                    tgt_padding_mask=tgt_input_mask
                )

                loss_dict = compute_zmatrix_loss(predictions, decoder_target, validity_mask)
                loss = loss_dict['loss']
        else:
            predictions = model(
                src_tokens=src_tokens,
                tgt_coords=decoder_input,
                src_padding_mask=src_mask,
                tgt_padding_mask=tgt_input_mask
            )

            loss_dict = compute_zmatrix_loss(predictions, decoder_target, validity_mask)
            loss = loss_dict['loss']

        # Accumulate metrics
        epoch_loss += loss.item()
        for key in epoch_metrics:
            epoch_metrics[key] += loss_dict[key]
        n_batches += 1

    # Average metrics
    avg_loss = epoch_loss / n_batches
    for key in epoch_metrics:
        epoch_metrics[key] /= n_batches

    return avg_loss, epoch_metrics
