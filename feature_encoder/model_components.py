#!/usr/bin/env python
# coding: utf-8

"""
Reusable transformer building blocks for molecular property prediction.

This module provides the core components used to build the hierarchical transformer:
- Positional encoding
- Cross-attention feedback (later encoder blocks attend to the predictions of earlier heads)
- Property prediction heads (classification, regression, sequence regression)

Prediction feedback
-------------------
A head with ``use_cross_attention=True`` returns, next to its prediction, ONE feedback token of shape
(batch, 1, d_model) that summarises that prediction. ``HierarchicalTransformer`` collects the tokens of all heads
attached at earlier blocks into a memory of shape (batch, K, d_model), and every later block cross-attends to it
before its self-attention. The token is built so that gradients flow back into the head that made the prediction:

- classification: the probability-weighted class embedding ``softmax(logits) @ E`` (not ``E[argmax]``);
- scalar regression: a linear embedding of the (normalised) value;
- sequence regression: a linear embedding of the whole predicted vector; angles enter as (sin, cos).

During training, ``teacher_forcing`` (a probability, drawn per molecule) replaces the prediction with the ground
truth, so the later blocks learn what the feedback means before the early heads are accurate (scheduled sampling).
For sequence heads only the valid positions are replaced; the padding positions stay the model's own outputs,
exactly as at inference, where no target mask is known.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Positional Encoding ---
class LearnedPositionalEncoding(nn.Module):
    """Learned positional embeddings for sequence modeling."""

    def __init__(self, d_model: int = 512, max_len: int = 512):
        """Initialize positional encoding.

        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)
        self.max_len = max_len
        self.d_model = d_model
        nn.init.normal_(self.pe.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to input.

        Args:
            x: Input tensor (batch_size, seq_len, d_model)

        Returns:
            x + positional embeddings
        """
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.max_len}")

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.pe(positions)
        return x + pos_emb


# --- Cross-Attention Feedback Module ---
class CrossAttention(nn.Module):
    """Gated, pre-norm cross-attention from the token sequence to the feedback tokens of earlier heads.

    ``x <- x + tanh(gate) * Dropout(MHA(LN(x), LN(memory), LN(memory)))``

    - Memory holds one token per earlier head (K tokens), each different, so the attention weights depend on the
      query: every SMILES/SELFIES token can pick which earlier predictions it uses.
    - ``add_zero_attn`` appends a zero key/value: each query can also attend to "nothing", which keeps the
      attention meaningful when K = 1 (a single key would otherwise always get weight 1, making the output
      independent of the query) and keeps rows with every memory token masked finite.
    - ``gate`` starts at 0, so a new feedback module is the identity at initialisation and the network opens it only
      as far as the feedback helps (Flamingo-style gated cross-attention).
    """

    def __init__(self, d_model: int = 512, nhead: int = 8, dropout: float = 0.1):
        """Initialize cross-attention.

        Args:
            d_model: Model dimension
            nhead: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.norm = nn.LayerNorm(d_model)          # query (token sequence) pre-norm
        self.memory_norm = nn.LayerNorm(d_model)   # key/value (feedback tokens) pre-norm
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True, add_zero_attn=True)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Apply gated cross-attention.

        Args:
            x: Query tensor (batch_size, seq_len, d_model): the token sequence
            memory: Key/Value tensor (batch_size, K, d_model): feedback tokens of earlier heads
            memory_mask: Optional (batch_size, K) bool mask, True for memory tokens to ignore

        Returns:
            Updated x, same shape
        """
        kv = self.memory_norm(memory)
        attn_out, _ = self.attn(self.norm(x), kv, kv, key_padding_mask=memory_mask, need_weights=False)
        return x + torch.tanh(self.gate) * self.dropout(attn_out)


def _teacher_forcing_draw(batch_size: int, probability: float, device: torch.device) -> torch.Tensor:
    """(batch_size, 1) float tensor: 1 for molecules whose feedback uses the ground truth, else 0."""
    return (torch.rand(batch_size, 1, device=device) < probability).float()


class _FeedbackMixin:
    """Shared feedback-token code of the heads: the learned "which property" embedding."""

    def _init_feedback_type(self, d_model: int):
        self.feedback_type = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.feedback_type, mean=0.0, std=0.02)

    def _token(self, emb: torch.Tensor) -> torch.Tensor:
        """(batch, d_model) embedding -> (batch, 1, d_model) feedback token tagged with this property's type."""
        return (emb + self.feedback_type).unsqueeze(1)


# --- Property Head ---
class PropertyHead(_FeedbackMixin, nn.Module):
    """Prediction head for a single property with an optional feedback token for cross-attention.

    Architecture:
        1. Prediction head (classification or regression) on the CLS token
        2. Optional feedback token (batch, 1, d_model) built differentiably from the prediction
    """

    def __init__(
        self,
        d_model: int = 512,
        task: str = "classification",
        num_classes: Optional[int] = None,
        use_cross_attention: bool = False
    ):
        """Initialize property head.

        Args:
            d_model: Model dimension
            task: "classification" or "regression"
            num_classes: Number of classes (for classification)
            use_cross_attention: Whether to produce a feedback token for later blocks
        """
        super().__init__()
        self.task = task
        self.d_model = d_model
        self.num_classes = num_classes
        self.use_cross_attention = use_cross_attention

        # Prediction head
        if task == "classification":
            assert num_classes is not None, "num_classes required for classification"
            self.head = nn.Linear(d_model, num_classes)
        elif task == "regression":
            self.head = nn.Linear(d_model, 1)
        else:
            raise ValueError("task must be 'classification' or 'regression'")

        # Feedback token (optional)
        if use_cross_attention:
            if task == "classification":
                self.pred_embedding = nn.Embedding(num_classes, d_model)   # used as soft lookup: probs @ weight
            else:
                self.pred_embedding = nn.Linear(1, d_model)
                # value normalisation (set from training-label statistics, saved in the state dict)
                self.register_buffer("feedback_shift", torch.zeros(1))
                self.register_buffer("feedback_scale", torch.ones(1))
            self._init_feedback_type(d_model)

    def forward(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        teacher_forcing: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            target: Ground truth (class indices or values, (batch_size,)); used only for teacher forcing
            target_mask: Unused (sequence heads only); accepted for a uniform head interface
            teacher_forcing: Probability, per molecule, of feeding back the ground truth instead of the
                prediction. Applied only in training mode and when ``target`` is given.

        Returns:
            logits: Prediction logits (batch_size, num_classes) or (batch_size, 1)
            feedback: Feedback token (batch_size, 1, d_model), or None if use_cross_attention=False
        """
        # Pool for prediction (use CLS token = first token)
        pooled = x[:, 0]  # (batch_size, d_model)
        logits = self.head(pooled)

        if not self.use_cross_attention:
            return logits, None

        use_truth = None
        if self.training and target is not None and teacher_forcing > 0.0:
            use_truth = _teacher_forcing_draw(logits.size(0), teacher_forcing, logits.device)

        if self.task == "classification":
            weights = logits.float().softmax(dim=-1)                                     # keeps uncertainty
            if use_truth is not None:
                truth = F.one_hot(target.long().view(-1), self.num_classes).to(weights.dtype)
                weights = use_truth * truth + (1.0 - use_truth) * weights
            emb = weights.to(self.pred_embedding.weight.dtype) @ self.pred_embedding.weight  # (batch, d_model)
        else:
            value = logits.float()                                                       # (batch, 1)
            if use_truth is not None:
                value = use_truth * target.float().view(-1, 1) + (1.0 - use_truth) * value
            value = (value - self.feedback_shift) / self.feedback_scale
            emb = self.pred_embedding(value.to(self.pred_embedding.weight.dtype))

        return logits, self._token(emb)


class SequenceRegressionHead(_FeedbackMixin, nn.Module):
    """Prediction head for variable-length sequence regression (e.g., ring plane angles).

    Outputs a fixed-size tensor where only the first N values are used per sample,
    determined by a mask. Unused outputs are ignored during loss computation.

    Example:
        - Molecule with 3 rings → 3 angles → use outputs[0:3], mask rest
        - Molecule with 15 rings → 105 angles → use all outputs[0:105]

    The feedback token is a linear embedding of the whole predicted vector (angles as sin/cos, other values
    normalised by training-label statistics). The number of valid positions is not known at inference, so the
    padding positions are embedded too; they carry the model's own outputs in training and at inference alike.
    """

    def __init__(
        self,
        d_model: int = 512,
        max_seq_len: int = 105,
        use_cross_attention: bool = False,
        circular: bool = False
    ):
        """Initialize sequence regression head.

        Args:
            d_model: Model dimension
            max_seq_len: Maximum sequence length (e.g., 105 for 15 rings → 15*14/2 angles)
            use_cross_attention: Whether to produce a feedback token for later blocks
            circular: Values are angles in degrees (2π-periodic); the feedback embeds their sin and cos
        """
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.use_cross_attention = use_cross_attention
        self.circular = circular
        self.task = "sequence_regression"

        # Prediction head: d_model → max_seq_len outputs
        self.head = nn.Linear(d_model, max_seq_len)

        # Feedback token (optional)
        if use_cross_attention:
            self.pred_embedding = nn.Linear(2 * max_seq_len if circular else max_seq_len, d_model)
            if not circular:
                self.register_buffer("feedback_shift", torch.zeros(1))
                self.register_buffer("feedback_scale", torch.ones(1))
            self._init_feedback_type(d_model)

    def forward(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        teacher_forcing: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            target: Ground truth (batch_size, n) with n <= max_seq_len (padded per batch); teacher forcing only
            target_mask: (batch_size, n), 1 at valid target positions; required with ``target``
            teacher_forcing: Probability, per molecule, of feeding back the ground truth at the valid positions.
                Applied only in training mode and when ``target`` and ``target_mask`` are given.

        Returns:
            predictions: Predicted sequence (batch_size, max_seq_len)
            feedback: Feedback token (batch_size, 1, d_model), or None if use_cross_attention=False
        """
        # Pool for prediction (use CLS token = first token)
        pooled = x[:, 0]  # (batch_size, d_model)
        predictions = self.head(pooled)  # (batch_size, max_seq_len)

        if not self.use_cross_attention:
            return predictions, None

        values = predictions.float()
        if (self.training and teacher_forcing > 0.0 and target is not None and target_mask is not None
                and target.size(1) > 0):
            n = min(target.size(1), self.max_seq_len)
            pad = self.max_seq_len - n
            truth = F.pad(target[:, :n].float(), (0, pad))
            valid = F.pad(target_mask[:, :n].float(), (0, pad))
            valid = valid * _teacher_forcing_draw(values.size(0), teacher_forcing, values.device)
            values = valid * truth + (1.0 - valid) * values

        if self.circular:
            rad = values * (math.pi / 180.0)
            features = torch.cat([rad.sin(), rad.cos()], dim=-1)
        else:
            features = (values - self.feedback_shift) / self.feedback_scale
        emb = self.pred_embedding(features.to(self.pred_embedding.weight.dtype))

        return predictions, self._token(emb)
