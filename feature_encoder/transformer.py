#!/usr/bin/env python
# coding: utf-8

"""
HIDRA-GEN: High-fidelity Inference of Descriptors, Rotamers and Atomic GEometries from Notation

Main training script for molecular property prediction from SMILES/SELFIES sequences.

Architecture:
    1. Token + positional embeddings
    2. Stack of N encoder blocks (shared across all predictions)
    3. Prediction heads attach to specific encoder blocks:
       - Multiple heads can attach to the same block (parallel multi-task)
       - Heads can attach to different blocks (hierarchical prediction)
       - Each head is a lightweight linear layer (classification or regression)
    4. Optional cross-attention feedback:
       - Heads can embed their predictions
       - Subsequent encoder blocks cross-attend to prediction embeddings
       - Enables information flow from earlier predictions to later encoders

Configuration modes:
    - Default: N blocks → all heads at last block (standard multi-task)
    - Parallel: N blocks → all heads at same block (shared representation)
    - Hierarchical: Heads at different blocks with cross-attention feedback
"""

import argparse
import json
import os
import pickle
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Import all components from the package
from tokenizers import LabelEncoder, SelfiesTokenizer, SmilesTokenizer, default_vocab_file, find_data_file, tokenizer_for, vocab_for_size
from dataset import H5SequenceDataset, collate_fn
from model import HierarchicalTransformer
from metrics import FocalLoss, compute_class_weights
from early_stopping import EarlyStoppingMonitor
from training import train_one_epoch, evaluate, calibrate_task_loss_weights, feedback_normalization_stats

# Reproducibility: seed is set in main() via --seed argument


def compute_combined_metric(property_metrics, property_configs):
    """Compute a combined validation metric for multi-property training.

    Combines classification and regression metrics into a single score (higher is better).
    Uses **equal weights** for all properties (validation metrics are already normalized).

    For classification:
        - Binary (2 classes): uses MCC (range -1 to 1), normalized to [0, 1]
        - Multi-class: uses macro_F1 (range 0 to 1)

    For regression:
        - Converts RMSE to score: 1 / (1 + RMSE), range (0, 1], higher is better

    Args:
        property_metrics: Dict of {prop_name: {metric_name: value, ...}}
        property_configs: List of property config dicts with 'name', 'task', 'num_classes'

    Returns:
        Tuple of (combined_score, component_scores_dict)
        combined_score: float in range [0, 1], higher is better
        component_scores_dict: {prop_name: normalized_score} for logging
    """
    scores = {}

    for prop_cfg in property_configs:
        prop_name = prop_cfg["name"]
        metrics = property_metrics.get(prop_name, {})

        if prop_cfg["task"] == "classification":
            num_classes = prop_cfg.get("num_classes", 2)
            if num_classes == 2:
                # Binary: use MCC, normalize from [-1, 1] to [0, 1]
                mcc = metrics.get("mcc", 0.0)
                scores[prop_name] = (mcc + 1.0) / 2.0  # Maps -1->0, 0->0.5, 1->1
            else:
                # Multi-class: use macro_F1 (already 0-1)
                scores[prop_name] = metrics.get("macro_f1", 0.0)
        else:
            # Regression: convert RMSE to score (higher is better)
            rmse = metrics.get("rmse", float("inf"))
            scores[prop_name] = 1.0 / (1.0 + rmse)  # Maps 0->1, inf->0

    # Equal weights: simple average
    combined = sum(scores.values()) / len(scores) if scores else 0.0

    return combined, scores


# --- Main Training Script ---
def main():
    """Main training loop with flexible attachment point architecture."""
    parser = argparse.ArgumentParser(description="Train Flexible Transformer for molecular property prediction")
    parser.add_argument("--mol_files", nargs='+', required=True, help="HDF5 files with molecules")
    parser.add_argument("--feat_files", nargs='+', required=True, help="HDF5 files with features")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--max_len", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--lr", type=float, default=1e-4,
        help="Learning rate (base: 1e-4 for batch_size=64; scale with: lr * (batch_size/64) / sqrt(n_encoder_blocks))")
    parser.add_argument("--d_model", type=int, default=512, help="Model dimension")
    parser.add_argument("--n_encoder_blocks", type=int, default=4, help="Number of encoder blocks in the stack")
    parser.add_argument("--mode", choices=["smiles", "selfies"], default="smiles", help="Input format")
    parser.add_argument(
        "--vocab_file",
        default=None,
        help="Vocabulary JSON (default: mol3d_data/smiles_vocab.json for SMILES, mol3d_data/selfies_vocab_v2.json "
             "for SELFIES)")
    parser.add_argument("--device", default=None, help="Device (cuda/cpu)")
    parser.add_argument(
        "--properties",
        nargs='+',
        default=["dimension", "ring_count", "chirality", "n_symmetry_planes",
                 "point_group", "planar_fit_error", "ring_plane_angles"],
        help="Properties to predict (subset of: dimension, ring_count, chirality, n_symmetry_planes, point_group, planar_fit_error, ring_plane_angles)"
    )
    parser.add_argument(
        "--attach_at_block",
        type=int,
        default=None,
        help="Default block index to attach prediction heads (default: last block). Can be overridden per property."
    )
    parser.add_argument(
        "--property_attach_blocks",
        nargs='*',
        default=[],
        help="Per-property attachment blocks as 'property:block' pairs (e.g., dimension:0 ring_count:1). Overrides --attach_at_block for specified properties."
    )
    parser.add_argument(
        "--enable_cross_attention",
        action="store_true",
        help="Enable cross-attention feedback: every head emits a token summarising its prediction (soft, "
             "differentiable), and each later encoder block cross-attends to the tokens of all heads attached at "
             "earlier blocks. Has no effect unless some heads attach before the last block "
             "(--property_attach_blocks). Default: off"
    )
    parser.add_argument(
        "--teacher_forcing_start",
        type=float,
        default=0.5,
        help="With --enable_cross_attention: probability, per molecule and head, that the feedback token carries "
             "the ground truth instead of the prediction in the first epoch (default: 0.5)"
    )
    parser.add_argument(
        "--teacher_forcing_end",
        type=float,
        default=0.0,
        help="Teacher-forcing probability in the last epoch; linear from --teacher_forcing_start (default: 0.0, so "
             "the last epochs train on the model's own predictions, as at inference)"
    )
    parser.add_argument(
        "--max_molecules",
        type=int,
        default=None,
        help="Maximum number of molecules to load (default: None = all molecules)"
    )
    parser.add_argument(
        "--scheduler",
        choices=["none", "onecycle", "plateau"],
        default="none",
        help="Learning rate scheduler: none (constant), onecycle (warmup+cosine), plateau (adaptive)"
    )
    parser.add_argument(
        "--warmup_pct",
        type=float,
        default=0.1,
        help="Warmup percentage for onecycle scheduler (default: 0.1 = 10%%)"
    )
    parser.add_argument(
        "--loss_fn",
        choices=["crossentropy", "focal"],
        default="crossentropy",
        help="Loss function for classification: crossentropy (standard) or focal (for imbalanced data)"
    )
    parser.add_argument(
        "--focal_gamma",
        type=float,
        default=2.0,
        help="Focal loss gamma parameter (focusing on hard examples, default: 2.0)"
    )
    parser.add_argument(
        "--focal_alpha",
        type=str,
        default="auto",
        choices=["auto", "none"],
        help="Focal loss alpha (class weights): 'auto' uses computed class weights, 'none' uses uniform weights"
    )
    parser.add_argument(
        "--task_loss_weights",
        type=str,
        default="auto",
        help="Per-task loss weights for multi-task balancing. 'auto' (default): calibrated so every task has the same "
             "loss magnitude, weight = 1 / loss of a predictor that knows only the training-label distribution "
             "(see training.calibrate_task_loss_weights). 'uniform': 1.0 for all (the behaviour before 2026-12). "
             "Or space-separated property:weight pairs, e.g. 'dimension:2.0 chirality:1.5' (unlisted: 1.0)."
    )
    parser.add_argument(
        "--loss_weight_calibration_batches",
        type=int,
        default=200,
        help="Training batches (a seeded random sample) used to calibrate --task_loss_weights auto (default: 200)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=".",
        help="Directory to save best_model.pt and test outputs (default: current directory)"
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop if no improvement in validation metric for N epochs (0=disable, default: 10)"
    )
    parser.add_argument(
        "--early_stop_overfit_patience",
        type=int,
        default=5,
        help="Stop if overfitting detected for N consecutive epochs (0=disable, default: 5)"
    )
    parser.add_argument(
        "--early_stop_warmup",
        type=int,
        default=5,
        help="Number of initial epochs to check for training instability (default: 5)"
    )
    parser.add_argument(
        "--early_stop_instability_threshold",
        type=float,
        default=7.0,
        help="Stop if loss change exceeds N× standard deviation in warmup period (default: 7.0)"
    )
    parser.add_argument(
        "--onecycle_div_factor",
        type=float,
        default=10.0,
        help="OneCycleLR initial LR divisor: initial_lr = max_lr / div_factor (default: 10.0)"
    )
    parser.add_argument(
        "--onecycle_final_div_factor",
        type=float,
        default=100.0,
        help="OneCycleLR final LR divisor: final_lr = max_lr / final_div_factor (default: 100.0)"
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint file (last_checkpoint.pt or best_model.pt) to resume training from (default: None = train from scratch)"
    )
    parser.add_argument(
        "--additional_epochs",
        type=int,
        default=None,
        help="Number of additional epochs to train when resuming (default: None = use --epochs as total)"
    )
    parser.add_argument(
        "--onecycle_resume_mode",
        type=str,
        default="restart",
        choices=["continue", "restart"],
        help="OneCycleLR resume behavior: 'continue' = preserve exact schedule state, 'restart' = create new schedule for remaining epochs (default: restart)"
    )
    parser.add_argument(
        "--keep_last_checkpoint",
        action="store_true",
        default=True,
        help="Keep last_checkpoint.pt after successful training completion (default: True). Use --no-keep_last_checkpoint to remove it."
    )
    parser.add_argument(
        "--no-keep_last_checkpoint",
        dest="keep_last_checkpoint",
        action="store_false",
        help="Remove last_checkpoint.pt after successful training completion"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--eval_test_during_training",
        action="store_true",
        default=False,
        help="Evaluate on test set every epoch during training to monitor overfitting (default: False)"
    )
    args = parser.parse_args()

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    print(f"Random seed: {args.seed}")

    device = torch.device(
        args.device if args.device is not None 
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print("Using device:", device)

    # Initialize tokenizer
    # Resumed runs keep the vocabulary stored in their checkpoint, so token ids keep their meaning.
    resume_vocab, resume_vocab_size = None, None
    if args.resume_from is not None:
        _ck = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        resume_vocab, resume_vocab_size = _ck.get("vocab"), _ck.get("vocab_size")
        if _ck.get("mode") not in (None, args.mode):
            raise ValueError(f"--mode {args.mode} but the checkpoint was trained with mode {_ck['mode']}")
        del _ck
    if resume_vocab is not None and args.vocab_file is None:
        tokenizer = tokenizer_for(args.mode, resume_vocab)
        vocab_file = "<checkpoint>"
    elif resume_vocab_size is not None and args.vocab_file is None:
        # older checkpoints store only the size: the vocabulary of that size, or the first tokens of a longer one
        vocab_file, vocab = vocab_for_size(args.mode, resume_vocab_size)
        tokenizer = tokenizer_for(args.mode, vocab)
    else:
        vocab_file = find_data_file(args.vocab_file) if args.vocab_file else default_vocab_file(args.mode)
        tokenizer = tokenizer_for(args.mode, vocab_file)
        if resume_vocab is not None and tokenizer.tokens != list(resume_vocab["tokens"]):
            raise ValueError(f"{vocab_file} differs from the vocabulary stored in {args.resume_from}")
    print(f"Vocabulary: {vocab_file} ({tokenizer.vocab_size} tokens)")

    # Initialize label encoder and fit on all data
    label_encoder = LabelEncoder()
    print("Fitting label encoder...")
    
    # Collect all labels from all files
    all_dimensions = []
    all_ring_counts = []
    all_symmetry_planes = []
    all_point_groups = []
    
    # Try both relative paths (from feature_encoder/ and from repo root)
    label_specs_file = "../mol3d_data/label_specs.json"
    if not os.path.exists(label_specs_file):
        label_specs_file = "mol3d_data/label_specs.json"
    with open(label_specs_file, "r") as f:
        label_specs = json.load(f)
    
    for feat_file in args.feat_files:
        with h5py.File(feat_file, "r") as f:
            all_dimensions.extend([d.decode("utf-8") for d in f["dimensions"][:]])
            
            # Point groups with "Other" mapping
            for pg in f["point_groups"][:]:
                pg_str = pg.decode("utf-8")
                if pg_str in label_specs["point_groups"]:
                    all_point_groups.append("Other")
                else:
                    all_point_groups.append(pg_str)

            # Symmetry planes with binning
            for sp in f["symmetry_planes"][:]:
                sp_int = int(sp)
                thresh = label_specs["symmetry_planes"]
                all_symmetry_planes.append(str(sp_int) if sp_int < thresh else f"{thresh}+")

            # Ring counts with binning
            for rc in f["nrings"][:]:
                thresh = label_specs["nrings"]
                all_ring_counts.append(str(rc) if rc < thresh else f"{thresh}+")
    
    label_encoder.fit("dimension", all_dimensions)
    label_encoder.fit("ring_count", all_ring_counts)
    label_encoder.fit("n_symmetry_planes", all_symmetry_planes)
    label_encoder.fit("point_group", all_point_groups)
    
    print(f"  Dimension classes: {label_encoder.get_num_classes('dimension')}")
    print(f"  Ring count classes: {label_encoder.get_num_classes('ring_count')}")
    print(f"  Symmetry plane classes: {label_encoder.get_num_classes('n_symmetry_planes')}")
    print(f"  Point group classes: {label_encoder.get_num_classes('point_group')}")

    # Create dataset
    dataset = H5SequenceDataset(
        args.mol_files,
        args.feat_files,
        tokenizer,
        label_encoder,
        label_specs_file=label_specs_file,
        mode=args.mode,
        max_len=args.max_len,
        max_molecules=args.max_molecules
    )

    # Tokens outside the vocabulary become <unk>; report them instead of training on them silently
    sample = random.Random(args.seed).sample(range(len(dataset.sequences)), min(20000, len(dataset.sequences)))
    coverage = tokenizer.coverage([dataset.sequences[i] for i in sample])
    print(f"Vocabulary coverage ({coverage['n_strings']} sampled strings): "
          f"{100 * coverage['fraction_with_unknown']:.2f}% contain <unk> tokens")
    if coverage["n_with_unknown"]:
        print(f"  WARNING: most frequent tokens outside the vocabulary: {coverage['unknown_tokens']}")

    # Split dataset
    n = len(dataset)
    ntrain = int(0.8 * n)
    nval = int(0.1 * n)
    train_ds, val_ds, test_ds = random_split(dataset, [ntrain, nval, n - ntrain - nval])

    # Optimized DataLoader with pin_memory and multiple workers for faster data transfer to GPU
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                             num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                           num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=2, pin_memory=True)

    print(f"Dataset: {ntrain} train, {nval} val, {n - ntrain - nval} test")

    # Define property configurations dynamically based on --properties argument
    all_property_info = {
        "dimension": {
            "task": "classification",
            "num_classes": label_encoder.get_num_classes("dimension")
        },
        "ring_count": {
            "task": "classification",
            "num_classes": label_encoder.get_num_classes("ring_count")
        },
        "chirality": {
            "task": "classification",
            "num_classes": 2
        },
        "n_symmetry_planes": {
            "task": "classification",
            "num_classes": label_encoder.get_num_classes("n_symmetry_planes")
        },
        "point_group": {
            "task": "classification",
            "num_classes": label_encoder.get_num_classes("point_group")
        },
        "planar_fit_error": {
            "task": "sequence_regression",
            "max_seq_len": 15  # Max for 15 rings: one error per ring
        },
        "ring_plane_angles": {
            "task": "sequence_regression",
            "max_seq_len": 105  # Max for 15 rings: 15*14/2 = 105 angles
        }
    }

    # Validate requested properties
    for prop in args.properties:
        if prop not in all_property_info:
            raise ValueError(f"Unknown property: {prop}. Valid properties: {list(all_property_info.keys())}")

    # Check if resuming from checkpoint - if so, load property configs from checkpoint
    # This ensures architecture (especially cross-attention) matches the checkpoint
    if args.resume_from is not None:
        if not os.path.exists(args.resume_from):
            raise FileNotFoundError(f"Checkpoint file not found: {args.resume_from}")

        print(f"\nLoading checkpoint architecture from: {args.resume_from}")
        checkpoint_temp = torch.load(args.resume_from, map_location="cpu", weights_only=False)

        # Use property_configs from checkpoint to ensure exact architecture match
        if "property_configs" in checkpoint_temp:
            property_configs = checkpoint_temp["property_configs"]

            # Extract properties and cross-attention flag from checkpoint
            checkpoint_properties = [cfg["name"] for cfg in property_configs]
            checkpoint_cross_attn = any(cfg.get("use_cross_attention", False) for cfg in property_configs)

            print(f"  Checkpoint properties: {checkpoint_properties}")
            print(f"  Checkpoint cross-attention: {checkpoint_cross_attn}")

            # Override args with checkpoint values if they differ (with warnings)
            if set(args.properties) != set(checkpoint_properties) or args.properties != checkpoint_properties:
                print(f"  Warning: Overriding --properties with checkpoint properties: {checkpoint_properties}")
                args.properties = checkpoint_properties

            if args.enable_cross_attention != checkpoint_cross_attn:
                print(f"  Warning: Overriding --enable_cross_attention={args.enable_cross_attention} with checkpoint value: {checkpoint_cross_attn}")
                args.enable_cross_attention = checkpoint_cross_attn
        else:
            raise ValueError("Checkpoint does not contain property_configs - cannot resume safely")

        del checkpoint_temp  # Free memory

        # Display configuration from checkpoint
        default_attach_block = args.attach_at_block if args.attach_at_block is not None else args.n_encoder_blocks - 1
        property_attach_map = {cfg["name"]: cfg["attach_at_block"] for cfg in property_configs}

        print(f"\nTraining properties (from checkpoint): {args.properties}")
        print(f"Encoder blocks: {args.n_encoder_blocks}")
        print(f"Property attachments (from checkpoint): {property_attach_map}")
        print(f"Cross-attention enabled (from checkpoint): {args.enable_cross_attention}")
    else:
        # Build property configs from scratch for new training
        # Determine default attachment block (last block if not specified)
        # Block indices are 0-indexed, so last block is n_encoder_blocks - 1
        default_attach_block = args.attach_at_block if args.attach_at_block is not None else args.n_encoder_blocks - 1

        # Parse per-property attachment blocks
        property_attach_map = {}
        for mapping in args.property_attach_blocks:
            if ':' not in mapping:
                raise ValueError(f"Invalid property_attach_blocks format: '{mapping}'. Expected 'property:block' (e.g., dimension:0)")
            prop_name, block_str = mapping.split(':', 1)
            try:
                block_idx = int(block_str)
            except ValueError:
                raise ValueError(f"Invalid block index in '{mapping}'. Expected integer after colon.")

            # Validate block index is within valid range
            if block_idx < 0 or block_idx >= args.n_encoder_blocks:
                raise ValueError(
                    f"Property '{prop_name}' has attach block {block_idx}, "
                    f"but must be in range [0, {args.n_encoder_blocks - 1}]"
                )

            property_attach_map[prop_name] = block_idx

        # Build property configs for selected properties
        # Each config specifies: task type, attachment point, cross-attention flag, num_classes (if classification)
        property_configs = []
        for i, prop_name in enumerate(args.properties):
            prop_info = all_property_info[prop_name]

            # Use per-property attachment if specified, otherwise use default
            attach_block = property_attach_map.get(prop_name, default_attach_block)

            config = {
                "name": prop_name,
                "task": prop_info["task"],  # "classification" or "regression"
                "attach_at_block": attach_block,  # Which encoder block output to attach head to
                "use_cross_attention": args.enable_cross_attention  # Whether to embed prediction for feedback
            }
            if "num_classes" in prop_info:
                config["num_classes"] = prop_info["num_classes"]  # Only for classification tasks
            property_configs.append(config)

        print(f"\nTraining properties: {args.properties}")
        print(f"Encoder blocks: {args.n_encoder_blocks}")
        print(f"Default attachment block: {default_attach_block}")
        if property_attach_map:
            print(f"Per-property attachments: {property_attach_map}")
        print(f"Cross-attention enabled: {args.enable_cross_attention}")

    # Create model
    model = HierarchicalTransformer(
        vocab_size=tokenizer.vocab_size,
        property_configs=property_configs,
        n_encoder_blocks=args.n_encoder_blocks,
        max_len=args.max_len,
        d_model=args.d_model,
        nhead=8,
        pad_idx=tokenizer.token_to_id["<pad>"]
    )
    model.to(device)
    if args.enable_cross_attention and not model.feedback_blocks:
        print("  Warning: --enable_cross_attention has no effect: every head attaches at the last block, so no "
              "later block can attend to the predictions. Attach heads earlier with --property_attach_blocks.")
    elif model.feedback_blocks:
        for b in model.feedback_blocks:
            print(f"  Feedback into block {b}: {model.feedback_sources(b)}")

    # Store loss function configuration in model for later use
    model.loss_fn_type = args.loss_fn
    model.focal_gamma = args.focal_gamma if args.loss_fn == "focal" else None

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Apply learning rate scaling formula: LR = (base_lr * batch_size / 64) / sqrt(n_encoder_blocks)
    # This scales LR based on batch size and model depth for optimal training
    import math
    batch_scale = args.batch_size / 64
    depth_scale = 1.0 / math.sqrt(args.n_encoder_blocks)
    scaled_lr = args.lr * batch_scale * depth_scale

    print(f"\nLearning rate configuration:")
    print(f"  Base LR (--lr): {args.lr:.6e}")
    print(f"  Batch size: {args.batch_size} (scale factor: {batch_scale:.2f}×)")
    print(f"  Encoder blocks: {args.n_encoder_blocks} (depth scale: {depth_scale:.4f}×)")
    print(f"  Final scaled LR: {scaled_lr:.6e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=scaled_lr)

    # Resume from checkpoint if specified
    start_epoch = 1
    best_val_metric_init = float('inf') if len(property_configs) == 1 and property_configs[0]["task"] == "regression" else 0.0

    if args.resume_from is not None:
        print(f"\nLoading checkpoint weights and optimizer state from: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)

        # Validate checkpoint compatibility
        if checkpoint["vocab_size"] != tokenizer.vocab_size:
            raise ValueError(f"Vocab size mismatch: checkpoint={checkpoint['vocab_size']}, current={tokenizer.vocab_size}")
        if checkpoint["n_encoder_blocks"] != args.n_encoder_blocks:
            raise ValueError(f"Encoder blocks mismatch: checkpoint={checkpoint['n_encoder_blocks']}, current={args.n_encoder_blocks}")
        if checkpoint["d_model"] != args.d_model:
            raise ValueError(f"Model dimension mismatch: checkpoint={checkpoint['d_model']}, current={args.d_model}")

        # Load model state
        model.load_state_dict(checkpoint["model_state_dict"])

        # Load optimizer state if available (backward compatibility)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print(f"  Loaded optimizer state")
        else:
            print(f"  Warning: Old checkpoint format detected (no optimizer state), starting optimizer from scratch")

        # Get epoch information (backward compatibility)
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
            print(f"  Checkpoint was saved at epoch {checkpoint['epoch']}")
        else:
            print(f"  Warning: Old checkpoint format detected (no epoch info), assuming epoch 0")
            start_epoch = 1

        best_val_metric_init = checkpoint.get("best_val_metric", best_val_metric_init)

        # Update learning rate if user provided a different one
        if args.lr != checkpoint["training_args"]["base_lr"]:
            print(f"  Warning: Overriding checkpoint LR {checkpoint['training_args']['scaled_lr']:.6e} with new scaled LR {scaled_lr:.6e}")
            for param_group in optimizer.param_groups:
                param_group['lr'] = scaled_lr

        # Determine total epochs
        if args.additional_epochs is not None:
            total_epochs = start_epoch - 1 + args.additional_epochs
            print(f"  Resuming from epoch {start_epoch} (completed {start_epoch - 1} epochs)")
            print(f"  Training for {args.additional_epochs} additional epochs (total: {total_epochs} epochs)")
        else:
            total_epochs = args.epochs
            remaining_epochs = total_epochs - (start_epoch - 1)
            print(f"  Resuming from epoch {start_epoch} (completed {start_epoch - 1} epochs)")
            print(f"  Training until epoch {total_epochs} ({remaining_epochs} remaining epochs)")

        # Update args.epochs to reflect total training epochs
        args.epochs = total_epochs

        print(f"  Best validation metric from checkpoint: {best_val_metric_init:.4f}")
        print(f"  Loaded optimizer state and model weights")
    else:
        print("\nTraining from scratch")

    # Determine best model selection criterion
    # For single property training, use task-appropriate metric
    # For multiple properties, use weighted average
    if len(property_configs) == 1:
        prop_cfg = property_configs[0]
        if prop_cfg["task"] == "classification":
            num_classes = prop_cfg["num_classes"]
            if num_classes == 2:
                # Binary: maximize MCC (robust to class imbalance)
                best_val_metric = best_val_metric_init if args.resume_from else -1.0
                best_metric_name = "val_MCC"
                maximize_metric = True
            else:
                # Multi-class: maximize macro_F1
                best_val_metric = best_val_metric_init if args.resume_from else 0.0
                best_metric_name = "val_macro_F1"
                maximize_metric = True
        else:
            # Regression: minimize RMSE
            best_val_metric = best_val_metric_init if args.resume_from else float("inf")
            best_metric_name = "val_RMSE"
            maximize_metric = False
    else:
        # Multiple properties: use combined metric (weighted average of normalized scores)
        best_val_metric = best_val_metric_init if args.resume_from else 0.0
        best_metric_name = "val_combined"
        maximize_metric = True

    # Compute class weights for imbalanced classification tasks
    print(f"\nComputing class weights for imbalanced classification (loss_fn: {args.loss_fn})...")
    class_weights = {}
    for prop_cfg in property_configs:
        if prop_cfg["task"] == "classification":
            prop_name = prop_cfg["name"]
            num_classes = prop_cfg["num_classes"]

            # Compute weights if using with loss function
            if args.loss_fn == "focal" and args.focal_alpha == "none":
                # Focal loss without alpha (uniform weights)
                print(f"  {prop_name}: Using focal loss with gamma={args.focal_gamma}, no class weights")
            else:
                # Compute class weights for CrossEntropyLoss or Focal Loss with alpha
                weights = compute_class_weights(train_loader, prop_name, num_classes, device)
                class_weights[prop_name] = weights
                if args.loss_fn == "focal":
                    print(f"  {prop_name}: Using focal loss with gamma={args.focal_gamma}, alpha weights: min={weights.min():.4f}, max={weights.max():.4f}, ratio={weights.max()/weights.min():.1f}:1")
                else:
                    print(f"  {prop_name}: Using CrossEntropyLoss with weights: min={weights.min():.4f}, max={weights.max():.4f}, ratio={weights.max()/weights.min():.1f}:1")

    # Task-level loss weights for multi-task balancing
    task_loss_weights = None
    weight_spec = args.task_loss_weights.strip().lower()
    property_names = [cfg["name"] for cfg in property_configs]
    if weight_spec == "auto" and len(property_configs) > 1:
        stored = None
        if args.resume_from is not None:
            stored = checkpoint.get("training_args", {}).get("task_loss_weights")
        if stored:
            task_loss_weights = {k: float(v) for k, v in stored.items() if k in property_names}
            print(f"\nTask loss weights (auto, from the checkpoint being resumed):")
        else:
            n_cal = args.loss_weight_calibration_batches * args.batch_size
            g = torch.Generator().manual_seed(args.seed)
            pick = torch.randperm(len(train_ds), generator=g)[:n_cal].tolist()
            cal_loader = DataLoader(torch.utils.data.Subset(train_ds, pick), batch_size=args.batch_size,
                                    shuffle=False, collate_fn=collate_fn, num_workers=4)
            print(f"\nCalibrating task loss weights to equal loss magnitudes on {len(pick)} training molecules...")
            task_loss_weights, reference_losses = calibrate_task_loss_weights(
                cal_loader, property_configs, device, class_weights=class_weights,
                loss_fn_type=args.loss_fn, focal_gamma=args.focal_gamma if args.loss_fn == "focal" else None,
                max_batches=args.loss_weight_calibration_batches)
            for name in property_names:
                print(f"  {name}: reference loss {reference_losses[name]:.4g}")
            print("Task loss weights (auto, weight = 1 / reference loss; every weighted task loss starts at ~1):")
        for name in property_names:
            print(f"  {name}: weight={task_loss_weights.get(name, 1.0):.4g}")
    elif weight_spec in ("auto", "uniform", "none", ""):
        print("\nTask loss weights: uniform (1.0 for every task)")
    else:
        task_loss_weights = {}
        print(f"\nParsing task-level loss weights for multi-task balancing...")
        for pair in args.task_loss_weights.split():
            prop_name, weight_str = pair.split(":")
            if prop_name not in property_names:
                raise ValueError(f"--task_loss_weights: {prop_name!r} is not a trained property ({property_names})")
            task_loss_weights[prop_name] = float(weight_str)
        for name in property_names:
            print(f"  {name}: weight={task_loss_weights.get(name, 1.0):.4g}")

    # Normalisation of regression values fed back as tokens (saved in the model's buffers; a resumed run keeps them)
    if model.feedback_blocks and args.resume_from is None:
        n_cal = args.loss_weight_calibration_batches * args.batch_size
        g = torch.Generator().manual_seed(args.seed)
        pick = torch.randperm(len(train_ds), generator=g)[:n_cal].tolist()
        fb_loader = DataLoader(torch.utils.data.Subset(train_ds, pick), batch_size=args.batch_size,
                               shuffle=False, collate_fn=collate_fn, num_workers=4)
        feedback_stats = feedback_normalization_stats(fb_loader, property_configs, device,
                                                      max_batches=args.loss_weight_calibration_batches)
        model.set_feedback_normalization(feedback_stats)
        for name, (shift, scale) in feedback_stats.items():
            print(f"  Feedback normalisation {name}: shift={shift:.4g}, scale={scale:.4g}")

    def teacher_forcing_for(epoch: int) -> float:
        """Linear schedule from --teacher_forcing_start (epoch 1) to --teacher_forcing_end (epoch --epochs)."""
        if not model.feedback_blocks:
            return 0.0
        frac = (epoch - 1) / max(1, args.epochs - 1)
        p = args.teacher_forcing_start + frac * (args.teacher_forcing_end - args.teacher_forcing_start)
        return min(1.0, max(0.0, p))

    # Create learning rate scheduler
    scheduler = None
    if args.scheduler == "onecycle":
        from torch.optim.lr_scheduler import OneCycleLR

        # Determine epochs for OneCycleLR scheduler
        # If resuming with restart mode, use remaining epochs; otherwise use total epochs
        if args.resume_from is not None and args.onecycle_resume_mode == "restart":
            # Restart mode: create new schedule for remaining epochs only
            scheduler_epochs = args.epochs - start_epoch
            print(f"\nOneCycleLR restart mode: Creating new schedule for {scheduler_epochs} remaining epochs")
        else:
            # Continue mode or training from scratch: use total epochs
            scheduler_epochs = args.epochs

        scheduler = OneCycleLR(
            optimizer,
            max_lr=scaled_lr,
            epochs=scheduler_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=args.warmup_pct,
            anneal_strategy='cos',
            div_factor=args.onecycle_div_factor,
            final_div_factor=args.onecycle_final_div_factor
        )
        print(f"\nUsing OneCycleLR scheduler:")
        print(f"  Warmup: {args.warmup_pct*100:.0f}% of training")
        print(f"  Max LR: {scaled_lr:.2e}")
        print(f"  Initial LR: {scaled_lr/args.onecycle_div_factor:.2e}")
        print(f"  Final LR: {scaled_lr/args.onecycle_final_div_factor:.2e}")
        print(f"  Div factors: initial={args.onecycle_div_factor}, final={args.onecycle_final_div_factor}")
    elif args.scheduler == "plateau":
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        # Use correct mode based on metric direction
        plateau_mode = 'max' if maximize_metric else 'min'

        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=plateau_mode,
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=True
        )
        print(f"\nUsing ReduceLROnPlateau scheduler:")
        print(f"  Mode: '{plateau_mode}' ({'higher is better' if maximize_metric else 'lower is better'})")
        print(f"  Factor: 0.5 (halve LR on plateau)")
        print(f"  Patience: 3 epochs")
        print(f"  Min LR: 1e-6")

        # Warn if early stopping patience is too low
        if args.early_stop_patience > 0 and args.early_stop_patience < 15:
            print(f"  ⚠️  WARNING: early_stop_patience={args.early_stop_patience} may be too low for plateau scheduler")
            print(f"      Plateau scheduler needs time to reduce LR and see improvement")
            print(f"      Recommended: --early_stop_patience 15 or higher")
    else:
        print(f"\nUsing constant learning rate: {scaled_lr:.2e}")

    # Load scheduler state if resuming and scheduler was used in checkpoint
    if args.resume_from is not None and scheduler is not None:
        # Only load scheduler state in "continue" mode for OneCycleLR
        if args.scheduler == "onecycle" and args.onecycle_resume_mode == "restart":
            print(f"  OneCycleLR restart mode: Starting fresh scheduler (not loading checkpoint state)")
        elif "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print(f"  Loaded scheduler state from checkpoint")
        else:
            print(f"  Warning: Checkpoint has no scheduler state, starting scheduler from scratch")

    # Initialize early stopping monitor
    early_stopping = EarlyStoppingMonitor(
        patience=args.early_stop_patience,
        overfit_patience=args.early_stop_overfit_patience,
        warmup_epochs=args.early_stop_warmup,
        instability_threshold=args.early_stop_instability_threshold,
        maximize_metric=maximize_metric,
        min_delta=1e-4
    )

    # Load early stopping state if resuming
    if args.resume_from is not None and "early_stopping_state_dict" in checkpoint:
        early_stopping.load_state_dict(checkpoint["early_stopping_state_dict"])
        print(f"  Loaded early stopping state from checkpoint")
        print(f"    Best metric: {early_stopping.best_metric:.4f} at epoch {early_stopping.best_epoch}")
        print(f"    Epochs without improvement: {early_stopping.epochs_without_improvement}")
        print(f"    Overfit counter: {early_stopping.overfit_counter}")

    print(f"\nEarly stopping configuration:")
    print(f"  Plateau patience: {args.early_stop_patience} epochs (0=disabled)")
    print(f"  Overfit patience: {args.early_stop_overfit_patience} epochs (0=disabled)")
    print(f"  Warmup period: {args.early_stop_warmup} epochs (instability checks)")
    print(f"  Instability threshold: {args.early_stop_instability_threshold}× std deviation")

    # Initialize training history CSV
    import csv
    os.makedirs(args.save_dir, exist_ok=True)
    history_path = os.path.join(args.save_dir, "training_history.csv")
    # Build header based on properties and their task types
    history_header = ["epoch", "train_loss", "val_loss", "val_rmse", "lr"]
    # Add combined metric column for multi-property training
    if len(property_configs) > 1:
        history_header.append("val_combined")
    for prop_cfg in property_configs:
        prop_name = prop_cfg["name"]
        if prop_cfg["task"] == "classification":
            history_header.extend([f"{prop_name}_val_acc", f"{prop_name}_val_f1", f"{prop_name}_val_mcc"])
            if args.eval_test_during_training:
                history_header.extend([f"{prop_name}_test_acc", f"{prop_name}_test_f1", f"{prop_name}_test_mcc"])
        else:  # regression
            history_header.extend([f"{prop_name}_val_rmse", f"{prop_name}_val_mae"])
            if args.eval_test_during_training:
                history_header.extend([f"{prop_name}_test_rmse", f"{prop_name}_test_mae"])
        # Add normalized score for combined metric (multi-property only)
        if len(property_configs) > 1:
            history_header.append(f"{prop_name}_val_score")

    # Write header if starting fresh, or append if resuming
    write_header = (start_epoch == 1) or not os.path.exists(history_path)
    history_file = open(history_path, "a" if not write_header else "w", newline="")
    history_writer = csv.DictWriter(history_file, fieldnames=history_header)
    if write_header:
        history_writer.writeheader()
        history_file.flush()

    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs + 1):
        # Training with per-property loss tracking
        # Pass scheduler for OneCycleLR (steps per batch), class weights, and task loss weights
        train_loss, train_property_losses, is_healthy = train_one_epoch(
            model, train_loader, optimizer, device, property_configs, bf16=True,
            scheduler=scheduler if args.scheduler == "onecycle" else None,
            class_weights=class_weights,
            task_loss_weights=task_loss_weights,
            teacher_forcing=teacher_forcing_for(epoch)
        )

        # Check training health (NaN/Inf detection)
        if not is_healthy:
            print("\n" + "="*70)
            print("TRAINING STOPPED: NaN/Inf detected in losses or gradients")
            print("="*70)
            print("This indicates severe numerical instability.")
            print("Recommendations:")
            print("  1. Reduce learning rate by 5-10×")
            print("  2. Enable gradient clipping (torch.nn.utils.clip_grad_norm_)")
            print("  3. Check for data quality issues (corrupted samples)")
            print("  4. Consider using mixed precision training with loss scaling")
            break

        # Evaluation with comprehensive metrics, class weights, and task loss weights
        val_mse, val_rmse, val_property_metrics = evaluate(
            model, val_loader, device, property_configs, bf16=True,
            class_weights=class_weights,
            compute_confusion=False,  # Don't compute confusion during training (saves time)
            task_loss_weights=task_loss_weights
        )

        # Print epoch summary with current learning rate
        current_lr = optimizer.param_groups[0]['lr']

        # Check if any property is regression to determine if RMSE should be shown
        has_regression = any(prop_cfg["task"] == "regression" for prop_cfg in property_configs)

        if has_regression:
            print(f"\nEpoch {epoch:3d} | Train loss: {train_loss:.4f} | Val RMSE: {val_rmse:.4f} | LR: {current_lr:.2e}")
        else:
            print(f"\nEpoch {epoch:3d} | Train loss: {train_loss:.4f} | LR: {current_lr:.2e}")

        # Print per-property training losses
        print("  Training losses per property:")
        for prop_name, loss_val in train_property_losses.items():
            print(f"    {prop_name:20s}: {loss_val:.4f}")

        # Print per-property validation metrics
        print("  Validation metrics per property:")
        for prop_name, metrics in val_property_metrics.items():
            # Find task type
            task = None
            num_classes = None
            for prop_cfg in property_configs:
                if prop_cfg["name"] == prop_name:
                    task = prop_cfg["task"]
                    num_classes = prop_cfg.get("num_classes", None)
                    break

            if task == "classification":
                # Show comprehensive classification metrics
                if num_classes == 2:
                    # Binary: show MCC, macro_F1
                    print(f"    {prop_name:20s}: MCC={metrics.get('mcc', 0):.4f}, macro_F1={metrics.get('macro_f1', 0):.4f}, acc={metrics['accuracy']:.2f}%")
                else:
                    # Multi-class: show macro_F1, weighted_F1, macro_recall
                    print(f"    {prop_name:20s}: macro_F1={metrics.get('macro_f1', 0):.4f}, w_F1={metrics.get('weighted_f1', 0):.4f}, m_recall={metrics.get('macro_recall', 0):.4f}, acc={metrics['accuracy']:.2f}%")
            else:  # regression
                print(f"    {prop_name:20s}: rmse={metrics['rmse']:.4f}, mae={metrics['mae']:.4f}")

        # Optional: Evaluate on test set during training to monitor overfitting
        if args.eval_test_during_training:
            test_mse_epoch, test_rmse_epoch, test_property_metrics_epoch = evaluate(
                model, test_loader, device, property_configs, bf16=True,
                class_weights=class_weights,
                compute_confusion=False,
                task_loss_weights=task_loss_weights
            )
            print("  Test metrics per property (overfitting monitor):")
            for prop_name, metrics in test_property_metrics_epoch.items():
                # Find task type
                task = None
                num_classes = None
                for prop_cfg in property_configs:
                    if prop_cfg["name"] == prop_name:
                        task = prop_cfg["task"]
                        num_classes = prop_cfg.get("num_classes", None)
                        break

                if task == "classification":
                    if num_classes == 2:
                        print(f"    {prop_name:20s}: MCC={metrics.get('mcc', 0):.4f}, macro_F1={metrics.get('macro_f1', 0):.4f}, acc={metrics['accuracy']:.2f}%")
                    else:
                        print(f"    {prop_name:20s}: macro_F1={metrics.get('macro_f1', 0):.4f}, w_F1={metrics.get('weighted_f1', 0):.4f}, m_recall={metrics.get('macro_recall', 0):.4f}, acc={metrics['accuracy']:.2f}%")
                else:
                    print(f"    {prop_name:20s}: rmse={metrics['rmse']:.4f}, mae={metrics['mae']:.4f}")

        # Get current validation metric for model selection (compute before history logging)
        if len(property_configs) == 1:
            prop_name = property_configs[0]["name"]
            if property_configs[0]["task"] == "classification":
                num_classes = property_configs[0]["num_classes"]
                if num_classes == 2:
                    current_val_metric = val_property_metrics[prop_name].get("mcc", 0.0)
                else:
                    current_val_metric = val_property_metrics[prop_name].get("macro_f1", 0.0)
            else:
                current_val_metric = val_rmse
        else:
            # Multiple properties: use combined metric (equal-weighted average)
            current_val_metric, component_scores = compute_combined_metric(
                val_property_metrics, property_configs
            )
            # Print component scores for transparency
            print(f"  Combined metric: {current_val_metric:.4f} (equal-weighted avg of {len(component_scores)} properties)")
            for prop_name, score in component_scores.items():
                print(f"    {prop_name:20s}: score={score:.4f}")

        # Write training history row
        current_lr = optimizer.param_groups[0]["lr"]
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_mse,
            "val_rmse": val_rmse,
            "lr": current_lr,
        }
        # Add combined metric and per-property scores for multi-property training
        if len(property_configs) > 1:
            history_row["val_combined"] = current_val_metric
            for prop_name, score in component_scores.items():
                history_row[f"{prop_name}_val_score"] = score
        # Get test metrics dict (may not exist if eval_test_during_training is False)
        test_metrics_dict = test_property_metrics_epoch if args.eval_test_during_training else {}
        for prop_cfg in property_configs:
            prop_name = prop_cfg["name"]
            val_m = val_property_metrics.get(prop_name, {})
            if prop_cfg["task"] == "classification":
                history_row[f"{prop_name}_val_acc"] = val_m.get("accuracy", 0)
                history_row[f"{prop_name}_val_f1"] = val_m.get("macro_f1", 0)
                history_row[f"{prop_name}_val_mcc"] = val_m.get("mcc", 0)
                if args.eval_test_during_training:
                    test_m = test_metrics_dict.get(prop_name, {})
                    history_row[f"{prop_name}_test_acc"] = test_m.get("accuracy", 0)
                    history_row[f"{prop_name}_test_f1"] = test_m.get("macro_f1", 0)
                    history_row[f"{prop_name}_test_mcc"] = test_m.get("mcc", 0)
            else:  # regression
                history_row[f"{prop_name}_val_rmse"] = val_m.get("rmse", 0)
                history_row[f"{prop_name}_val_mae"] = val_m.get("mae", 0)
                if args.eval_test_during_training:
                    test_m = test_metrics_dict.get(prop_name, {})
                    history_row[f"{prop_name}_test_rmse"] = test_m.get("rmse", 0)
                    history_row[f"{prop_name}_test_mae"] = test_m.get("mae", 0)
        history_writer.writerow(history_row)
        history_file.flush()

        # Step ReduceLROnPlateau scheduler (steps per epoch based on validation metric)
        if scheduler is not None and args.scheduler == "plateau":
            scheduler.step(current_val_metric)

        # Check early stopping conditions
        should_stop = early_stopping.update(epoch, train_loss, current_val_metric)
        if should_stop:
            print("\n" + "="*70)
            print("EARLY STOPPING TRIGGERED")
            print("="*70)
            print(early_stopping.stop_reason)
            print("="*70)
            break

        # Save best model
        is_best = (current_val_metric > best_val_metric) if maximize_metric else (current_val_metric < best_val_metric)
        if is_best:
            best_val_metric = current_val_metric
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_val_metric": best_val_metric,
                "property_configs": property_configs,
                "vocab_size": tokenizer.vocab_size,
                "mode": args.mode,
                "vocab": tokenizer.vocab_dict(),
                "max_len": args.max_len,
                "d_model": args.d_model,
                "n_encoder_blocks": args.n_encoder_blocks,
                "label_encoder": label_encoder,
                "class_weights": class_weights,  # Save class weights for reproducibility
                "val_property_metrics": val_property_metrics,
                "scheduler_type": args.scheduler,
                "training_args": {
                    "base_lr": args.lr,
                    "scaled_lr": scaled_lr,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "warmup_pct": args.warmup_pct,
                    "n_encoder_blocks": args.n_encoder_blocks,
                    "seed": args.seed,
                    "loss_fn": args.loss_fn,
                    "task_loss_weights": task_loss_weights,
                    "vocab_file": vocab_file,
                    "teacher_forcing_start": args.teacher_forcing_start,
                    "teacher_forcing_end": args.teacher_forcing_end,
                }
            }
            if scheduler is not None:
                checkpoint["scheduler_state_dict"] = scheduler.state_dict()
            checkpoint["early_stopping_state_dict"] = early_stopping.state_dict()

            # Save to specified directory (creates directory if needed)
            os.makedirs(args.save_dir, exist_ok=True)
            model_path = os.path.join(args.save_dir, "best_model.pt")
            torch.save(checkpoint, model_path)
            print(f"  -> Saved best model to {model_path} ({best_metric_name}: {current_val_metric:.4f})")

        # Save periodic checkpoint (last_checkpoint.pt) after every epoch
        # Allows resuming from exact point if job terminates early (e.g., a cluster's time limit)
        last_checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_metric": best_val_metric,
            "property_configs": property_configs,
            "vocab_size": tokenizer.vocab_size,
            "mode": args.mode,
            "vocab": tokenizer.vocab_dict(),
            "max_len": args.max_len,
            "d_model": args.d_model,
            "n_encoder_blocks": args.n_encoder_blocks,
            "label_encoder": label_encoder,
            "class_weights": class_weights,
            "val_property_metrics": val_property_metrics,
            "scheduler_type": args.scheduler,
            "training_args": {
                "base_lr": args.lr,
                "scaled_lr": scaled_lr,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "warmup_pct": args.warmup_pct,
                "n_encoder_blocks": args.n_encoder_blocks,
                "seed": args.seed,
                "loss_fn": args.loss_fn,
                "task_loss_weights": task_loss_weights,
                "vocab_file": vocab_file,
                "teacher_forcing_start": args.teacher_forcing_start,
                "teacher_forcing_end": args.teacher_forcing_end,
            }
        }
        if scheduler is not None:
            last_checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        last_checkpoint["early_stopping_state_dict"] = early_stopping.state_dict()

        os.makedirs(args.save_dir, exist_ok=True)
        last_checkpoint_path = os.path.join(args.save_dir, "last_checkpoint.pt")
        torch.save(last_checkpoint, last_checkpoint_path)

    # Close training history file
    history_file.close()
    print(f"\nTraining history saved to: {history_path}")

    # Reload best model for final test evaluation (if last epoch is worse than best)
    best_model_path = os.path.join(args.save_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        best_checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        best_epoch = best_checkpoint.get('epoch', 'unknown')
        best_metric_from_ckpt = best_checkpoint.get('best_val_metric', best_val_metric)

        # Check if current_val_metric exists (may not if training broke on first epoch)
        try:
            last_metric = current_val_metric
            last_epoch_num = epoch
        except NameError:
            # Training broke before any validation, use best model
            print(f"\n{'='*70}")
            print(f"MODEL SELECTION FOR FINAL TEST EVALUATION")
            print(f"{'='*70}")
            print(f"  Best model:  epoch {best_epoch}, {best_metric_name}={best_metric_from_ckpt:.4f}")
            print(f"  Last epoch:  No validation completed (training broke early)")
            print(f"  -> Loading best model")
            model.load_state_dict(best_checkpoint["model_state_dict"])
        else:
            # Compare last epoch metric with best model metric
            if maximize_metric:
                last_is_worse = last_metric < best_metric_from_ckpt
                comparison = "lower" if last_is_worse else "equal/higher"
            else:
                last_is_worse = last_metric > best_metric_from_ckpt
                comparison = "higher" if last_is_worse else "equal/lower"

            print(f"\n{'='*70}")
            print(f"MODEL SELECTION FOR FINAL TEST EVALUATION")
            print(f"{'='*70}")
            print(f"  Best model:  epoch {best_epoch}, {best_metric_name}={best_metric_from_ckpt:.4f}")
            print(f"  Last epoch:  epoch {last_epoch_num}, {best_metric_name}={last_metric:.4f} ({comparison})")

            if last_is_worse:
                print(f"  -> Loading best model (last epoch is worse)")
                model.load_state_dict(best_checkpoint["model_state_dict"])
            else:
                print(f"  -> Using last epoch model (equal or better than best)")
    else:
        print(f"\nWarning: best_model.pt not found, using last epoch model for test evaluation")

    # Final validation evaluation (confirm best model performance)
    val_mse_final, val_rmse_final, val_property_metrics_final = evaluate(
        model, val_loader, device, property_configs, bf16=True,
        class_weights=class_weights,
        compute_confusion=True,  # Compute confusion matrices for validation set
        task_loss_weights=task_loss_weights
    )

    print(f"\n{'='*70}")
    print(f"FINAL VALIDATION RESULTS (best model)")
    print(f"{'='*70}")

    has_regression = any(prop_cfg["task"] == "regression" for prop_cfg in property_configs)
    if has_regression:
        print(f"Overall Val RMSE: {val_rmse_final:.4f} (MSE {val_mse_final:.6f})")

    print(f"\nPer-property validation metrics:")
    for prop_name, metrics in val_property_metrics_final.items():
        task = None
        num_classes = None
        for prop_cfg in property_configs:
            if prop_cfg["name"] == prop_name:
                task = prop_cfg["task"]
                num_classes = prop_cfg.get("num_classes", None)
                break

        if task == "classification":
            if num_classes == 2:
                print(f"  {prop_name:20s}: MCC={metrics.get('mcc', 0):.4f}, macro_F1={metrics.get('macro_f1', 0):.4f}, acc={metrics['accuracy']:.2f}%")
            else:
                print(f"  {prop_name:20s}: macro_F1={metrics.get('macro_f1', 0):.4f}, w_F1={metrics.get('weighted_f1', 0):.4f}, m_recall={metrics.get('macro_recall', 0):.4f}, acc={metrics['accuracy']:.2f}%")
        else:
            print(f"  {prop_name:20s}: rmse={metrics['rmse']:.4f}, mae={metrics['mae']:.4f}")

    # Compute and print combined metric for validation
    if len(property_configs) > 1:
        val_combined_final, val_component_scores = compute_combined_metric(
            val_property_metrics_final, property_configs
        )
        print(f"\n  Combined metric: {val_combined_final:.4f}")

    # Final test evaluation with confusion matrices
    test_mse, test_rmse, test_property_metrics = evaluate(
        model, test_loader, device, property_configs, bf16=True,
        class_weights=class_weights,
        compute_confusion=True,  # Compute confusion matrices for test set
        task_loss_weights=task_loss_weights
    )

    print(f"\n{'='*70}")
    print(f"FINAL TEST RESULTS (best model)")
    print(f"{'='*70}")

    # Only show overall RMSE if there are regression tasks
    has_regression = any(prop_cfg["task"] == "regression" for prop_cfg in property_configs)
    if has_regression:
        print(f"Overall Test RMSE: {test_rmse:.4f} (MSE {test_mse:.6f})")

    print(f"\nPer-property test metrics:")
    for prop_name, metrics in test_property_metrics.items():
        # Find task type
        task = None
        num_classes = None
        for prop_cfg in property_configs:
            if prop_cfg["name"] == prop_name:
                task = prop_cfg["task"]
                num_classes = prop_cfg.get("num_classes", None)
                break

        if task == "classification":
            # Show comprehensive test metrics
            if num_classes == 2:
                # Binary classification
                print(f"  {prop_name:20s}: MCC={metrics.get('mcc', 0):.4f}, macro_F1={metrics.get('macro_f1', 0):.4f}, acc={metrics['accuracy']:.2f}%")
            else:
                # Multi-class
                print(f"  {prop_name:20s}: macro_F1={metrics.get('macro_f1', 0):.4f}, w_F1={metrics.get('weighted_f1', 0):.4f}, m_recall={metrics.get('macro_recall', 0):.4f}, acc={metrics['accuracy']:.2f}%")

            # Print confusion matrix and per-class metrics if available
            if "confusion_matrix" in metrics:
                print(f"\n  Confusion Matrix for {prop_name}:")
                cm = metrics["confusion_matrix"]
                print(f"    Shape: {cm.shape} (true × pred)")
                print(f"    Confusion matrix saved in test_property_metrics")

                if "per_class_metrics" in metrics:
                    print(f"\n  Per-class metrics for {prop_name}:")
                    print(f"    {'Class':<8} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
                    print(f"    {'-'*60}")
                    for class_idx, class_metrics in metrics["per_class_metrics"].items():
                        print(f"    {class_idx:<8} {class_metrics['precision']:<12.4f} {class_metrics['recall']:<12.4f} {class_metrics['f1']:<12.4f} {int(class_metrics['support']):<10}")
                print()  # Extra newline for readability
        else:  # regression
            print(f"  {prop_name:20s}: rmse={metrics['rmse']:.4f}, mae={metrics['mae']:.4f}")

    # Save comprehensive validation metrics to JSON
    val_metrics_summary = {}
    for prop_name, metrics in val_property_metrics_final.items():
        val_metrics_summary[prop_name] = {
            k: float(v) if isinstance(v, (np.floating, np.integer)) else v
            for k, v in metrics.items()
            if k not in ["confusion_matrix", "per_class_metrics", "all_predictions", "all_targets", "all_probabilities"]
        }
    if len(property_configs) > 1:
        val_metrics_summary["_combined"] = val_combined_final

    val_metrics_path = os.path.join(args.save_dir, "val_metrics.json")
    with open(val_metrics_path, "w") as f:
        json.dump(val_metrics_summary, f, indent=2)
    print(f"\nValidation metrics summary saved to: {val_metrics_path}")

    # Save validation confusion matrices
    if any("confusion_matrix" in m for m in val_property_metrics_final.values()):
        val_confusion_path = os.path.join(args.save_dir, "val_confusion_matrices.pkl")
        with open(val_confusion_path, "wb") as f:
            pickle.dump(val_property_metrics_final, f)
        print(f"Validation confusion matrices saved to: {val_confusion_path}")

    # Save comprehensive test metrics to JSON (without confusion matrix - too large)
    test_metrics_summary = {}
    for prop_name, metrics in test_property_metrics.items():
        # Remove numpy arrays and non-JSON-serializable objects
        test_metrics_summary[prop_name] = {
            k: float(v) if isinstance(v, (np.floating, np.integer)) else v
            for k, v in metrics.items()
            if k not in ["confusion_matrix", "per_class_metrics", "all_predictions", "all_targets", "all_probabilities"]
        }
    # Add combined metric for test set too
    if len(property_configs) > 1:
        test_combined, _ = compute_combined_metric(test_property_metrics, property_configs)
        test_metrics_summary["_combined"] = test_combined

    test_metrics_path = os.path.join(args.save_dir, "test_metrics.json")
    with open(test_metrics_path, "w") as f:
        json.dump(test_metrics_summary, f, indent=2)
    print(f"Test metrics summary saved to: {test_metrics_path}")

    # Save confusion matrices and detailed per-class metrics to pickle
    if any("confusion_matrix" in m for m in test_property_metrics.values()):
        confusion_path = os.path.join(args.save_dir, "test_confusion_matrices.pkl")
        with open(confusion_path, "wb") as f:
            pickle.dump(test_property_metrics, f)
        print(f"Test confusion matrices saved to: {confusion_path}")
        print(f"Load with: import pickle; metrics = pickle.load(open('{confusion_path}', 'rb'))")

    print(f"\nBest validation {best_metric_name}: {best_val_metric:.4f}")
    print("Training complete!")

    # Clean up periodic checkpoint after successful completion (if configured)
    # last_checkpoint.pt is useful for resuming interrupted training
    last_checkpoint_path = os.path.join(args.save_dir, "last_checkpoint.pt")
    if os.path.exists(last_checkpoint_path):
        if not args.keep_last_checkpoint:
            os.remove(last_checkpoint_path)
            print(f"Removed temporary checkpoint: {last_checkpoint_path}")
        else:
            print(f"Keeping periodic checkpoint: {last_checkpoint_path}")


if __name__ == "__main__":
    main()
