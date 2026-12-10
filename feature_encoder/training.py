#!/usr/bin/env python
# coding: utf-8

"""
Training and evaluation loops for the transformer model.

Handles forward/backward passes, metric computation, and logging.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from metrics import (
    classification_accuracy,
    compute_mae,
    circular_mse_loss,
    circular_mae_loss,
    compute_classification_metrics,
    FocalLoss
)


# --- Loss construction shared by training, evaluation and loss-weight calibration ---
def build_loss_functions(
    property_configs: List[Dict],
    loss_fn_type: str = "crossentropy",
    focal_gamma: Optional[float] = None,
    class_weights: Dict[str, torch.Tensor] = None,
) -> Dict[str, Optional[nn.Module]]:
    """Loss module per property: CrossEntropy / Focal for classification (with optional class weights), MSE for
    scalar regression, None for masked sequence regression (computed in `property_loss`)."""
    loss_functions = {}
    for prop_cfg in property_configs:
        name = prop_cfg["name"]
        if prop_cfg["task"] == "classification":
            if loss_fn_type == "focal":
                alpha = class_weights.get(name) if class_weights else None
                loss_functions[name] = FocalLoss(alpha=alpha, gamma=focal_gamma if focal_gamma is not None else 2.0)
            elif class_weights is not None and name in class_weights:
                loss_functions[name] = nn.CrossEntropyLoss(weight=class_weights[name])
            else:
                loss_functions[name] = nn.CrossEntropyLoss()
        elif prop_cfg["task"] == "sequence_regression":
            loss_functions[name] = None
        else:
            loss_functions[name] = nn.MSELoss()
    return loss_functions


def _model_loss_functions(model: nn.Module, property_configs: List[Dict], class_weights) -> Dict[str, Optional[nn.Module]]:
    loss_fn_type = getattr(model, "loss_fn_type", "crossentropy")
    return build_loss_functions(property_configs, loss_fn_type, getattr(model, "focal_gamma", None), class_weights)


def property_loss(
    prop_cfg: Dict,
    prop_pred: torch.Tensor,
    batch_targets: Dict[str, torch.Tensor],
    loss_fn: Optional[nn.Module],
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """Unweighted loss of one property on one batch, and the number of values it averages over.

    Classification: CrossEntropy / Focal. Scalar regression: MSE. Sequence regression: MSE over the valid
    (unmasked) positions; circular (wrapped) squared error in radians for ring_plane_angles.
    """
    name = prop_cfg["name"]
    prop_target = batch_targets[name]
    if prop_cfg["task"] == "classification":
        return loss_fn(prop_pred, prop_target.long()), prop_target.size(0)
    if prop_cfg["task"] == "sequence_regression":
        # prop_pred: (batch, max_seq_len), prop_target / mask: (batch, max_len_in_batch)
        mask = batch_targets[name + "_mask"]
        pred = prop_pred[:, :prop_target.size(1)]
        if name == "ring_plane_angles":
            diff = (pred - prop_target) * (torch.pi / 180.0)
            squared_error = torch.atan2(torch.sin(diff), torch.cos(diff)) ** 2
        else:
            squared_error = (pred - prop_target) ** 2
        n_valid = mask.sum()
        if n_valid > 0:
            return (squared_error * mask).sum() / n_valid, int(n_valid.item())
        # No valid positions in this batch (all molecules have 0 rings / ring pairs)
        return torch.tensor(0.0, device=device, requires_grad=prop_pred.requires_grad), 0
    return loss_fn(prop_pred.squeeze(-1), prop_target.float()), prop_target.size(0)


@torch.no_grad()
def calibrate_task_loss_weights(
    dataloader: DataLoader,
    property_configs: List[Dict],
    device: torch.device,
    class_weights: Dict[str, torch.Tensor] = None,
    loss_fn_type: str = "crossentropy",
    focal_gamma: Optional[float] = None,
    max_batches: int = 200,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Per-task loss weights that give every task the same loss magnitude.

    The reference magnitude of a task is the loss of an uninformed predictor that knows only the training-label
    distribution, computed with the same loss functions as training (class weights and focal loss included):
      - classification: constant logits log(p_c), p_c the class frequencies;
      - scalar / sequence regression: the mean of the valid targets (circular mean for ring_plane_angles).
    Weight = 1 / reference loss, so every weighted task loss starts at 1.0 and a weighted loss below 1 means the
    model beats the label distribution by that factor. Without this, a cross-entropy of ~1 swamps a planar-fit MSE
    of ~1e-4 Å² and the regression heads barely shape the shared encoder.

    The reference does not depend on the random initialisation of the heads, so it is the same for every seed.

    Returns:
        (weights, reference_losses), both {prop_name: float}. A task whose reference loss is 0 or could not be
        measured (no valid targets in the batches seen) keeps weight 1.0.
    """
    batches = []
    for k, (_, _, targets) in enumerate(dataloader):
        if k >= max_batches:
            break
        batches.append({name: t.to(device) for name, t in targets.items()})
    if not batches:
        raise ValueError("calibrate_task_loss_weights: the data loader is empty")

    # Label statistics of the uninformed predictor
    constants = {}
    for prop_cfg in property_configs:
        name = prop_cfg["name"]
        if prop_cfg["task"] == "classification":
            n_classes = prop_cfg["num_classes"]
            counts = torch.zeros(n_classes, dtype=torch.float64, device=device)
            for b in batches:
                counts += torch.bincount(b[name].long().flatten(), minlength=n_classes)[:n_classes].double()
            prior = (counts + 0.5) / (counts.sum() + 0.5 * n_classes)       # Jeffreys smoothing: no log(0)
            constants[name] = prior.log().float()
        elif prop_cfg["task"] == "sequence_regression":
            values = torch.cat([b[name][b[name + "_mask"] > 0].flatten() for b in batches])
            if values.numel() == 0:
                constants[name] = None
            elif name == "ring_plane_angles":
                rad = values.double() * (torch.pi / 180.0)
                constants[name] = float(torch.atan2(rad.sin().mean(), rad.cos().mean()) * 180.0 / torch.pi)
            else:
                constants[name] = float(values.double().mean())
        else:
            constants[name] = float(torch.cat([b[name].float().flatten() for b in batches]).double().mean())

    loss_functions = build_loss_functions(property_configs, loss_fn_type, focal_gamma, class_weights)
    weights, references = {}, {}
    for prop_cfg in property_configs:
        name = prop_cfg["name"]
        if constants[name] is None:
            print(f"  {name}: no valid targets in {len(batches)} calibration batches, weight 1.0")
            weights[name], references[name] = 1.0, float("nan")
            continue
        total, count = 0.0, 0
        for b in batches:
            n = b[name].size(0)
            if prop_cfg["task"] == "classification":
                pred = constants[name].unsqueeze(0).expand(n, -1)
            elif prop_cfg["task"] == "sequence_regression":
                pred = torch.full((n, b[name].size(1)), constants[name], device=device)
            else:
                pred = torch.full((n, 1), constants[name], device=device)
            loss, n_values = property_loss(prop_cfg, pred, b, loss_functions[name], device)
            # weighted as in training: per molecule for classification / scalar, per valid value for sequences
            total += float(loss) * n_values
            count += n_values
        reference = total / count if count else 0.0
        references[name] = reference
        if not np.isfinite(reference) or reference <= 0.0:
            print(f"  {name}: reference loss {reference:.3g}, weight 1.0")
            weights[name] = 1.0
        else:
            weights[name] = 1.0 / reference
    return weights, references

@torch.no_grad()
def feedback_normalization_stats(
    dataloader: DataLoader,
    property_configs: List[Dict],
    device: torch.device,
    max_batches: int = 200,
) -> Dict[str, Tuple[float, float]]:
    """(shift, scale) = (mean, std) of the valid training targets of each regression head with feedback.

    Regression values are normalised with these before they are embedded as feedback tokens; without it a
    planar-fit error of ~0.01 Å would barely move its embedding. Angles (ring_plane_angles, or "circular": True)
    are embedded as sin/cos and need none. Properties with fewer than two valid targets get (0, 1).
    """
    wanted = [cfg for cfg in property_configs
              if cfg.get("use_cross_attention", False) and cfg["task"] in ("regression", "sequence_regression")
              and not cfg.get("circular", cfg["name"] == "ring_plane_angles")]
    if not wanted:
        return {}
    values = {cfg["name"]: [] for cfg in wanted}
    for k, (_, _, targets) in enumerate(dataloader):
        if k >= max_batches:
            break
        for cfg in wanted:
            name = cfg["name"]
            t = targets[name].float()
            if cfg["task"] == "sequence_regression":
                t = t[targets[name + "_mask"] > 0]
            values[name].append(t.flatten())
    stats = {}
    for name, chunks in values.items():
        v = torch.cat(chunks).double() if chunks else torch.empty(0, dtype=torch.float64)
        if v.numel() < 2 or not torch.isfinite(v).all() or float(v.std()) <= 0.0:
            stats[name] = (0.0, 1.0)
        else:
            stats[name] = (float(v.mean()), float(v.std()))
    return stats


# --- Training & Evaluation ---
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    property_configs: List[Dict],
    bf16: bool = True,
    scheduler = None,
    class_weights: Dict[str, torch.Tensor] = None,
    task_loss_weights: Dict[str, float] = None,
    teacher_forcing: float = 0.0
) -> Tuple[float, Dict[str, float], bool]:
    """Train for one epoch with per-property loss tracking and health checks.

    Args:
        model: Model to train
        dataloader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        property_configs: List of property configurations with 'name' and 'task' keys
        bf16: Whether to use bfloat16 autocast
        scheduler: Optional learning rate scheduler (OneCycleLR steps per batch)
        class_weights: Optional dict of class weights for imbalanced classification {prop_name: weights_tensor}
        task_loss_weights: Optional dict of per-task loss weights for multi-task balancing {prop_name: weight}
        teacher_forcing: Probability that a feedback token carries the ground truth instead of the prediction
            (scheduled sampling; only matters for heads with use_cross_attention)

    Returns:
        epoch_loss: Average total training loss
        property_losses: Dictionary of per-property losses {prop_name: loss_value}
        is_healthy: False if NaN/Inf detected in losses or gradients, True otherwise
    """
    model.train()
    epoch_loss = 0.0
    is_healthy = True  # Track if NaN/Inf detected

    # Track per-property losses
    property_losses = {prop_cfg["name"]: 0.0 for prop_cfg in property_configs}
    property_counts = {prop_cfg["name"]: 0 for prop_cfg in property_configs}

    # Build loss functions for each property
    loss_functions = _model_loss_functions(model, property_configs, class_weights)

    for batch_inputs, batch_masks, batch_targets in dataloader:
        batch_inputs = batch_inputs.to(device)
        batch_masks = batch_masks.to(device)
        batch_targets = {k: v.to(device) for k, v in batch_targets.items()}

        optimizer.zero_grad()

        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if bf16 else torch.autocast("cuda", enabled=False)
        )

        with autocast_ctx:
            batch_outputs = model(batch_inputs, batch_masks, targets=batch_targets, teacher_forcing=teacher_forcing)
            batch_loss = 0.0

            # Accumulate loss for each property
            for prop_cfg in property_configs:
                prop_name = prop_cfg["name"]
                if prop_name not in batch_outputs:
                    continue

                prop_loss, _ = property_loss(prop_cfg, batch_outputs[prop_name], batch_targets,
                                             loss_functions[prop_name], device)

                # Apply task-level loss weight for multi-task balancing
                task_weight = 1.0
                if task_loss_weights is not None and prop_name in task_loss_weights:
                    task_weight = task_loss_weights[prop_name]

                batch_loss += task_weight * prop_loss

                # Track per-property loss (unweighted for monitoring)
                property_losses[prop_name] += prop_loss.item() * batch_inputs.size(0)
                property_counts[prop_name] += batch_inputs.size(0)

        batch_loss.backward()

        # Check for NaN/Inf in gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                if not torch.isfinite(param.grad).all():
                    print(f"  WARNING: NaN/Inf detected in gradients for parameter: {name}")
                    is_healthy = False
                    break

        # Check if loss is finite
        if not torch.isfinite(batch_loss):
            print(f"  WARNING: NaN/Inf detected in batch loss: {batch_loss.item()}")
            is_healthy = False

        optimizer.step()

        # Step scheduler if OneCycleLR (steps per batch)
        if scheduler is not None:
            scheduler.step()

        epoch_loss += batch_loss.item() * batch_inputs.size(0)

    # Compute averages
    epoch_loss /= len(dataloader.dataset)
    for prop_name in property_losses:
        if property_counts[prop_name] > 0:
            property_losses[prop_name] /= property_counts[prop_name]

    # Final check for NaN/Inf in epoch loss
    if not np.isfinite(epoch_loss):
        is_healthy = False

    return epoch_loss, property_losses, is_healthy

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    property_configs: List[Dict],
    bf16: bool = False,
    class_weights: Dict[str, torch.Tensor] = None,
    compute_confusion: bool = False,
    task_loss_weights: Dict[str, float] = None
) -> Tuple[float, float, Dict[str, Dict[str, any]]]:
    """Evaluate model with comprehensive per-property metrics.

    Args:
        model: Model to evaluate
        dataloader: Validation/test data loader
        device: Device to evaluate on
        property_configs: List of property configurations with 'name' and 'task' keys
        bf16: Whether to use bfloat16 autocast
        class_weights: Optional dict of class weights for imbalanced classification
        compute_confusion: Whether to compute confusion matrices for classification tasks
        task_loss_weights: Optional dict of per-task loss weights for multi-task balancing {prop_name: weight}

    Returns:
        mse: Overall MSE (for backward compatibility)
        rmse: Overall RMSE (for backward compatibility)
        property_metrics: Dictionary of per-property metrics:
            For classification: {"loss": float, "accuracy": float, "confusion_matrix": array (if requested)}
            For regression: {"loss": float, "rmse": float, "mae": float}
    """
    model.eval()
    eval_loss = 0.0

    # Initialize metric accumulators per property
    property_metrics = {}
    for prop_cfg in property_configs:
        prop_name = prop_cfg["name"]
        task = prop_cfg["task"]

        if task == "classification":
            property_metrics[prop_name] = {
                "loss": 0.0,
                "correct": 0,
                "total": 0,
                "all_predictions": [],
                "all_targets": [],
                "all_probabilities": [],  # For AUPRC computation
                "num_classes": prop_cfg.get("num_classes", 0)
            }
            # Initialize confusion matrix if requested
            if compute_confusion:
                num_classes = prop_cfg.get("num_classes", 0)
                property_metrics[prop_name]["confusion_matrix"] = np.zeros((num_classes, num_classes), dtype=np.int64)
        elif task == "sequence_regression":
            # Variable-length sequence regression
            property_metrics[prop_name] = {
                "loss": 0.0,
                "mae": 0.0,
                "n_valid_total": 0  # Total number of valid (non-masked) predictions
            }
        else:  # scalar regression
            property_metrics[prop_name] = {
                "loss": 0.0,
                "mae": 0.0,
                "count": 0
            }

    # Build loss functions for each property
    loss_functions = _model_loss_functions(model, property_configs, class_weights)

    with torch.no_grad():
        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if bf16 else torch.autocast("cuda", enabled=False)
        )

        with autocast_ctx:
            for batch_inputs, batch_masks, batch_targets in dataloader:
                batch_inputs = batch_inputs.to(device)
                batch_masks = batch_masks.to(device)
                batch_targets = {k: v.to(device) for k, v in batch_targets.items()}

                batch_outputs = model(batch_inputs, batch_masks)
                batch_loss = 0.0

                # Accumulate metrics for each property
                for prop_cfg in property_configs:
                    prop_name = prop_cfg["name"]
                    if prop_name not in batch_outputs:
                        continue

                    prop_target = batch_targets[prop_name]
                    prop_pred = batch_outputs[prop_name]
                    task = prop_cfg["task"]

                    if task == "classification":
                        # Compute cross-entropy loss
                        prop_loss = loss_functions[prop_name](prop_pred, prop_target.long())
                        property_metrics[prop_name]["loss"] += prop_loss.item() * batch_inputs.size(0)

                        # Compute accuracy
                        predictions = prop_pred.argmax(dim=-1)
                        correct = (predictions == prop_target).sum().item()
                        property_metrics[prop_name]["correct"] += correct
                        property_metrics[prop_name]["total"] += batch_inputs.size(0)

                        # Track predictions, targets, and probabilities for comprehensive metrics
                        property_metrics[prop_name]["all_predictions"].extend(predictions.cpu().numpy().tolist())
                        property_metrics[prop_name]["all_targets"].extend(prop_target.cpu().numpy().tolist())

                        # Softmax probabilities for AUPRC
                        probabilities = F.softmax(prop_pred, dim=-1)
                        property_metrics[prop_name]["all_probabilities"].extend(probabilities.cpu().numpy().tolist())

                        # Apply task-level loss weight for multi-task balancing
                        task_weight = 1.0
                        if task_loss_weights is not None and prop_name in task_loss_weights:
                            task_weight = task_loss_weights[prop_name]
                        batch_loss += task_weight * prop_loss

                    elif task == "sequence_regression":
                        # Masked loss and MAE for variable-length sequences
                        # prop_pred: (batch_size, max_seq_len) e.g., (256, 105)
                        # prop_target: (batch_size, max_len_in_batch) e.g., (256, 6)
                        # Need to slice predictions to match target size
                        mask = batch_targets[prop_name + "_mask"]  # (batch_size, max_len_in_batch)
                        batch_max_len = prop_target.size(1)

                        # Slice predictions to match batch's max length
                        prop_pred_sliced = prop_pred[:, :batch_max_len]  # (batch_size, max_len_in_batch)

                        # Use circular MSE for angles (periodic values)
                        if prop_name == "ring_plane_angles":
                            # Convert to radians
                            pred_rad = prop_pred_sliced * (torch.pi / 180.0)
                            true_rad = prop_target * (torch.pi / 180.0)

                            # Compute wrapped angular difference using atan2
                            diff = torch.atan2(torch.sin(pred_rad - true_rad), torch.cos(pred_rad - true_rad))
                            squared_error = diff ** 2  # Squared circular distance

                            # Circular MAE (absolute angular difference)
                            abs_error = torch.abs(diff)
                        else:
                            # Standard squared error for non-angular sequences
                            squared_error = (prop_pred_sliced - prop_target) ** 2
                            abs_error = torch.abs(prop_pred_sliced - prop_target)

                        masked_error = squared_error * mask

                        # Compute MSE loss only over valid (non-masked) positions
                        n_valid = mask.sum()
                        if n_valid > 0:
                            prop_loss = masked_error.sum() / n_valid
                            property_metrics[prop_name]["loss"] += prop_loss.item() * n_valid.item()

                            # Compute MAE (circular for angles, standard otherwise)
                            masked_abs_error = abs_error * mask
                            mae = masked_abs_error.sum().item()
                            property_metrics[prop_name]["mae"] += mae
                            property_metrics[prop_name]["n_valid_total"] += n_valid.item()

                            # Apply task-level loss weight for multi-task balancing
                            task_weight = 1.0
                            if task_loss_weights is not None and prop_name in task_loss_weights:
                                task_weight = task_loss_weights[prop_name]
                            batch_loss += task_weight * prop_loss
                        else:
                            # No valid angles in this batch
                            prop_loss = torch.tensor(0.0, device=device)
                            # Apply task-level loss weight for multi-task balancing
                            task_weight = 1.0
                            if task_loss_weights is not None and prop_name in task_loss_weights:
                                task_weight = task_loss_weights[prop_name]
                            batch_loss += task_weight * prop_loss

                    else:  # scalar regression
                        prop_pred_squeezed = prop_pred.squeeze(-1)
                        prop_target_float = prop_target.float()

                        # Compute MSE loss
                        prop_loss = loss_functions[prop_name](prop_pred_squeezed, prop_target_float)
                        property_metrics[prop_name]["loss"] += prop_loss.item() * batch_inputs.size(0)

                        # Compute MAE
                        mae = torch.abs(prop_pred_squeezed - prop_target_float).sum().item()
                        property_metrics[prop_name]["mae"] += mae
                        property_metrics[prop_name]["count"] += batch_inputs.size(0)

                        # Apply task-level loss weight for multi-task balancing
                        task_weight = 1.0
                        if task_loss_weights is not None and prop_name in task_loss_weights:
                            task_weight = task_loss_weights[prop_name]
                        batch_loss += task_weight * prop_loss

                eval_loss += batch_loss.item() * batch_inputs.size(0)

    # Compute final metrics
    final_property_metrics = {}
    for prop_name, metrics in property_metrics.items():
        final_property_metrics[prop_name] = {}

        # Find task type for this property
        task = None
        for prop_cfg in property_configs:
            if prop_cfg["name"] == prop_name:
                task = prop_cfg["task"]
                break

        if task == "classification":
            # Average loss
            final_property_metrics[prop_name]["loss"] = metrics["loss"] / metrics["total"]

            # Compute comprehensive classification metrics
            preds = np.array(metrics["all_predictions"])
            targets = np.array(metrics["all_targets"])
            probs = np.array(metrics["all_probabilities"])
            num_classes = metrics["num_classes"]

            # Use our comprehensive metrics function
            comp_metrics = compute_classification_metrics(
                predictions=preds,
                targets=targets,
                probabilities=probs,
                num_classes=num_classes
            )

            # Add all metrics to final output
            final_property_metrics[prop_name].update(comp_metrics)

            # Determine primary metric based on number of classes
            if num_classes == 2:
                # Binary classification: MCC as primary (robust to class imbalance)
                final_property_metrics[prop_name]["primary_metric"] = "mcc"
                final_property_metrics[prop_name]["secondary_metric"] = "macro_f1"
            else:
                # Multi-class: macro_f1 as primary
                final_property_metrics[prop_name]["primary_metric"] = "macro_f1"
                final_property_metrics[prop_name]["secondary_metric"] = "weighted_f1"

            # Compute confusion matrix if requested
            if compute_confusion and "confusion_matrix" in metrics:
                preds = np.array(metrics["all_predictions"])
                targets = np.array(metrics["all_targets"])
                num_classes = metrics["confusion_matrix"].shape[0]

                # Build confusion matrix
                for pred, target in zip(preds, targets):
                    metrics["confusion_matrix"][target, pred] += 1

                final_property_metrics[prop_name]["confusion_matrix"] = metrics["confusion_matrix"]

                # Compute per-class precision, recall, F1
                final_property_metrics[prop_name]["per_class_metrics"] = {}
                for class_idx in range(num_classes):
                    tp = metrics["confusion_matrix"][class_idx, class_idx]
                    fp = metrics["confusion_matrix"][:, class_idx].sum() - tp
                    fn = metrics["confusion_matrix"][class_idx, :].sum() - tp

                    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

                    final_property_metrics[prop_name]["per_class_metrics"][class_idx] = {
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "support": metrics["confusion_matrix"][class_idx, :].sum()
                    }

        elif task == "sequence_regression":
            # Variable-length sequence regression
            n_valid = metrics["n_valid_total"]
            if n_valid > 0:
                mse_val = metrics["loss"] / n_valid
                final_property_metrics[prop_name]["loss"] = mse_val
                final_property_metrics[prop_name]["rmse"] = mse_val ** 0.5
                final_property_metrics[prop_name]["mae"] = metrics["mae"] / n_valid
            else:
                # No valid angles in entire dataset
                final_property_metrics[prop_name]["loss"] = 0.0
                final_property_metrics[prop_name]["rmse"] = 0.0
                final_property_metrics[prop_name]["mae"] = 0.0

        else:  # scalar regression
            # Average loss (MSE), compute RMSE and MAE
            mse_val = metrics["loss"] / metrics["count"]
            final_property_metrics[prop_name]["loss"] = mse_val
            final_property_metrics[prop_name]["rmse"] = mse_val ** 0.5
            final_property_metrics[prop_name]["mae"] = metrics["mae"] / metrics["count"]

    # Overall metrics (for backward compatibility)
    mse = eval_loss / len(dataloader.dataset)
    rmse = mse ** 0.5

    return mse, rmse, final_property_metrics


