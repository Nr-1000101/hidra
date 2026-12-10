#!/usr/bin/env python
# coding: utf-8

"""
Main transformer model architecture for molecular property prediction.

This module contains the HierarchicalTransformer model with flexible attachment points.
"""

from typing import List, Dict, Optional

import torch
import torch.nn as nn

from model_components import (
    LearnedPositionalEncoding,
    CrossAttention,
    PropertyHead,
    SequenceRegressionHead
)

# --- Hierarchical Transformer ---
class HierarchicalTransformer(nn.Module):
    """Flexible Transformer for molecular property prediction with attachment points.

    Architecture:
        1. Token + positional embeddings
        2. Stack of N encoder blocks (configurable)
        3. Prediction heads attached to specific encoder blocks:
           - Multiple heads can attach to the same block
           - Heads can attach to any block (0 to N-1)
           - Each head optionally emits a feedback token summarising its prediction
        4. Cross-attention feedback: before each block i, the token sequence cross-attends to the feedback tokens
           of ALL heads attached at blocks < i (one token per head, accumulated, not overwritten). Feedback modules
           exist only for blocks that can receive feedback; each starts as the identity (gate = 0).

    Example configurations:
        - Default: N=4 blocks, 1 head attached to block 3 (last)
        - Parallel: N=2 blocks, 7 heads attached to block 1 (all parallel)
        - Hierarchical: Head1@block0 (feedback) → Head2@block1 (feedback) → Head3@block2
          (block 1 attends to 1 token, block 2 to 2 tokens)
    """

    def __init__(
        self,
        vocab_size: int,
        property_configs: List[Dict],
        n_encoder_blocks: int = 4,
        max_len: int = 512,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        pad_idx: int = 0
    ):
        """Initialize flexible transformer.

        Args:
            vocab_size: Size of token vocabulary
            property_configs: List of dicts with property configurations:
                [
                    {
                        "name": "dimension",
                        "task": "classification",
                        "num_classes": 5,
                        "attach_at_block": 1,  # Attach head to block 1 output
                        "use_cross_attention": True  # Feed the prediction back to blocks 2, 3, ...
                    },
                    {
                        "name": "ring_count",
                        "task": "classification",
                        "num_classes": 7,
                        "attach_at_block": 3,
                        "use_cross_attention": False
                    },
                    ...
                ]
                Sequence-regression configs may set "circular" (default: True for ring_plane_angles).
            n_encoder_blocks: Total number of encoder blocks in stack
            max_len: Maximum sequence length
            d_model: Model dimension
            nhead: Number of attention heads
            dim_feedforward: FFN dimension
            dropout: Dropout probability
            pad_idx: Padding token index
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.n_encoder_blocks = n_encoder_blocks

        # Validate n_encoder_blocks
        if n_encoder_blocks < 1:
            raise ValueError(f"n_encoder_blocks must be >= 1, got {n_encoder_blocks}")

        # Token embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = LearnedPositionalEncoding(d_model, max_len)

        # Create stack of encoder blocks (individual layers for flexible attachment)
        self.encoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward, dropout, batch_first=True
            )
            for _ in range(n_encoder_blocks)
        ])

        # Create property heads
        self.property_heads = nn.ModuleDict()
        self.property_configs = {}

        for cfg in property_configs:
            prop_name = cfg["name"]
            self.property_configs[prop_name] = cfg

            # Use SequenceRegressionHead for variable-length sequence tasks
            if cfg["task"] == "sequence_regression":
                self.property_heads[prop_name] = SequenceRegressionHead(
                    d_model=d_model,
                    max_seq_len=cfg.get("max_seq_len", 105),
                    use_cross_attention=cfg.get("use_cross_attention", False),
                    circular=cfg.get("circular", prop_name == "ring_plane_angles")
                )
            else:
                # Standard PropertyHead for classification and scalar regression
                self.property_heads[prop_name] = PropertyHead(
                    d_model=d_model,
                    task=cfg["task"],
                    num_classes=cfg.get("num_classes"),
                    use_cross_attention=cfg.get("use_cross_attention", False)
                )

        # Group properties by attachment block for efficient processing
        self.attachment_map = {}  # block_idx -> [property_names]
        for cfg in property_configs:
            attach_block = cfg.get("attach_at_block", n_encoder_blocks - 1)

            # Validate attachment block is within valid range
            if attach_block < 0 or attach_block >= n_encoder_blocks:
                raise ValueError(
                    f"Property '{cfg['name']}' has attach_at_block={attach_block}, "
                    f"but must be in range [0, {n_encoder_blocks - 1}]"
                )

            if attach_block not in self.attachment_map:
                self.attachment_map[attach_block] = []
            self.attachment_map[attach_block].append(cfg["name"])

        # Feedback cross-attention only where a block can receive feedback: after the first block that has a
        # feedback-enabled head. A feedback head on the last block has no later block and feeds nothing.
        feedback_attach = [cfg.get("attach_at_block", n_encoder_blocks - 1)
                           for cfg in property_configs if cfg.get("use_cross_attention", False)]
        first_source = min(feedback_attach) if feedback_attach else n_encoder_blocks
        self.feedback_blocks = list(range(first_source + 1, n_encoder_blocks))
        self.feedback_attn = nn.ModuleDict({
            str(i): CrossAttention(d_model, nhead, dropout) for i in self.feedback_blocks
        })

    # --- Feedback helpers ---
    def feedback_sources(self, block_idx: int) -> List[str]:
        """Names of the feedback heads whose tokens block ``block_idx`` attends to, in memory order."""
        return [name for b in sorted(self.attachment_map) if b < block_idx
                for name in self.attachment_map[b]
                if self.property_heads[name].use_cross_attention]

    def set_feedback_normalization(self, stats: Dict[str, tuple]) -> None:
        """Set (shift, scale) used to normalise regression values before they are embedded as feedback.

        Args:
            stats: {property_name: (shift, scale)}; properties without normalisation buffers are ignored.
                Stored in buffers, so they are saved and restored with the state dict.
        """
        for name, (shift, scale) in stats.items():
            head = self.property_heads[name] if name in self.property_heads else None
            if head is None or not hasattr(head, "feedback_scale"):
                continue
            if not scale > 0:
                raise ValueError(f"feedback scale for {name} must be > 0, got {scale}")
            head.feedback_shift.fill_(float(shift))
            head.feedback_scale.fill_(float(scale))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        """Load checkpoints of the previous feedback design.

        Models before 2026-12 built a ``cross_attn_modules`` entry for every block after the first, used or not.
        In checkpoints trained without feedback (the released weights) those parameters were never used and are
        dropped here. Checkpoints trained with the old feedback (argmax embeddings copied to every position) cannot
        be mapped onto the new design and are refused with an explanation.
        """
        legacy = [k for k in state_dict if k.startswith(prefix + "cross_attn_modules.")]
        if legacy:
            used_old_feedback = any(k.startswith(prefix + "property_heads.") and ".pred_embedding." in k
                                    for k in state_dict)
            if used_old_feedback:
                raise RuntimeError(
                    "This checkpoint was trained with the old cross-attention feedback (before 2026-12: argmax "
                    "prediction embeddings broadcast to every position). That design is not supported any more; "
                    "retrain with --enable_cross_attention, or load it with the repository version it was "
                    "trained with.")
            for k in legacy:
                del state_dict[k]
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        targets: Optional[Dict[str, torch.Tensor]] = None,
        teacher_forcing: float = 0.0
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through encoder stack with head attachments.

        Args:
            input_ids: Token IDs (batch_size, seq_len)
            attention_mask: Attention mask (batch_size, seq_len) where 1=valid, 0=padding
            targets: Optional batch targets ({name: tensor, name + "_mask": tensor} as built by collate_fn), used
                only for teacher forcing of the feedback tokens
            teacher_forcing: Probability, per molecule and head, that a feedback token carries the ground truth
                instead of the prediction. Used only in training mode; evaluation always feeds back predictions.

        Returns:
            Dictionary of predictions for each property (keyed by property name)
        """
        # Embed tokens and add positional encoding
        x = self.token_emb(input_ids)
        x = self.pos_enc(x)

        outputs = {}
        memory = []  # feedback tokens (batch, 1, d_model) of all heads so far, in attachment order
        targets = targets or {}
        src_key_padding_mask = ~attention_mask.bool()

        # Process encoder blocks sequentially
        for block_idx, encoder_block in enumerate(self.encoder_blocks):

            # Cross-attend from the token sequence to every earlier prediction
            if memory and str(block_idx) in self.feedback_attn:
                x = self.feedback_attn[str(block_idx)](x, torch.cat(memory, dim=1))

            # Process through encoder block (self-attention + FFN)
            x = encoder_block(x, src_key_padding_mask=src_key_padding_mask)

            # Apply any prediction heads attached at this block
            for prop_name in self.attachment_map.get(block_idx, []):
                logits, feedback = self.property_heads[prop_name](
                    x,
                    target=targets.get(prop_name),
                    target_mask=targets.get(prop_name + "_mask"),
                    teacher_forcing=teacher_forcing,
                )
                outputs[prop_name] = logits
                if feedback is not None:
                    memory.append(feedback)

        return outputs
