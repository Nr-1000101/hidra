#!/usr/bin/env python
# coding: utf-8

"""
Encoder-Decoder transformer for autoregressive internal coordinate generation.

This module implements a decoder that takes SMILES/SELFIES input (via encoder)
and autoregressively generates 3D internal coordinates (Z-matrix format).
"""

from typing import Optional, Tuple, Dict
import math

import torch
import torch.nn as nn

from model_components import LearnedPositionalEncoding


# --- Coordinate Embedding ---
class CoordinateEmbedding(nn.Module):
    """Embed Z-matrix coordinates using separate streams for r, theta, and phi.

    Phi (dihedral) is embedded as [sin(phi), cos(phi)] to handle its circular
    nature correctly — values at +180° and -180° map to the same representation.

    r and theta are normalized to roughly unit scale before embedding.

    Args:
        d_model: Total embedding dimension. Split as d_r = d_theta = d_model//3,
                 d_phi = d_model - 2*(d_model//3) to sum exactly to d_model.
    """

    def __init__(self, d_model: int = 512):
        super().__init__()
        d_r = d_model // 3
        d_theta = d_model // 3
        d_phi = d_model - 2 * (d_model // 3)  # absorbs remainder

        self.r_embed = nn.Linear(1, d_r)
        self.theta_embed = nn.Linear(1, d_theta)
        self.phi_embed = nn.Linear(2, d_phi)   # input: [sin(phi), cos(phi)]

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Embed coordinates.

        Args:
            coords: (batch_size, seq_len, 3) — [r (Å), theta (deg), phi (deg)]

        Returns:
            Embedding (batch_size, seq_len, d_model)
        """
        r = coords[..., 0:1]        # (batch, seq, 1)
        theta = coords[..., 1:2]    # (batch, seq, 1)
        phi = coords[..., 2]        # (batch, seq)

        # Normalize to roughly unit scale
        r_norm = r / 1.5                   # typical bond ~1.5 Å → ≈1.0
        theta_norm = theta / 180.0         # [0, 180] → [0, 1]

        # Circular encoding for phi
        phi_rad = torch.deg2rad(phi)
        sincos = torch.stack([torch.sin(phi_rad), torch.cos(phi_rad)], dim=-1)  # (batch, seq, 2)

        r_emb = self.r_embed(r_norm)
        theta_emb = self.theta_embed(theta_norm)
        phi_emb = self.phi_embed(sincos)

        return torch.cat([r_emb, theta_emb, phi_emb], dim=-1)  # (batch, seq, d_model)


# --- Internal Coordinate Prediction Head ---
class CoordinatePredictionHead(nn.Module):
    """Prediction head for internal coordinates.

    Predicts Z-matrix elements:
        - r (bond length): sigmoid-scaled to [r_min, r_max]
        - theta (bond angle): sigmoid-scaled to [theta_min, theta_max]
        - phi (dihedral): predicted as raw sin/cos logits, reconstructed via atan2.
          This eliminates the discontinuity at the ±180° boundary that sigmoid
          scaling introduces.
    """

    def __init__(
        self,
        d_model: int = 512,
        r_min: float = 0.5,
        r_max: float = 3.0,
        theta_min: float = 0.0,
        theta_max: float = 180.0,
    ):
        """Initialize coordinate prediction head.

        Args:
            d_model: Model dimension
            r_min: Minimum bond length in Angstroms
            r_max: Maximum bond length in Angstroms
            theta_min: Minimum bond angle in degrees
            theta_max: Maximum bond angle in degrees
        """
        super().__init__()
        self.d_model = d_model

        self.register_buffer('r_min', torch.tensor(r_min))
        self.register_buffer('r_max', torch.tensor(r_max))
        self.register_buffer('theta_min', torch.tensor(theta_min))
        self.register_buffer('theta_max', torch.tensor(theta_max))

        self.r_head = nn.Linear(d_model, 1)
        self.theta_head = nn.Linear(d_model, 1)
        # Phi: two heads, no activation — sin and cos are unbounded regression targets
        self.phi_sin_head = nn.Linear(d_model, 1)
        self.phi_cos_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predict internal coordinates.

        Args:
            x: Decoder output (batch_size, seq_len, d_model)

        Returns:
            Dictionary with keys:
                - 'r': Bond lengths (batch_size, seq_len) in Angstroms
                - 'theta': Bond angles (batch_size, seq_len) in degrees
                - 'phi': Dihedral angles (batch_size, seq_len) in degrees, via atan2
                - 'sin_phi': Raw sin logits (batch_size, seq_len)
                - 'cos_phi': Raw cos logits (batch_size, seq_len)
                - 'r_logits': Raw logits for r (before sigmoid)
                - 'theta_logits': Raw logits for theta (before sigmoid)
        """
        r_logits = self.r_head(x).squeeze(-1)
        theta_logits = self.theta_head(x).squeeze(-1)
        # tanh bounds sin/cos to [-1, 1], matching the physical range of sin/cos.
        # Without this, linear heads output unbounded values, making the phi MSE
        # loss (and its gradients) arbitrarily large — the primary cause of the
        # catastrophic training collapse observed near peak OneCycleLR.
        sin_phi = torch.tanh(self.phi_sin_head(x).squeeze(-1))
        cos_phi = torch.tanh(self.phi_cos_head(x).squeeze(-1))

        r = self.r_min + (self.r_max - self.r_min) * torch.sigmoid(r_logits)
        theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(theta_logits)
        phi = torch.rad2deg(torch.atan2(sin_phi, cos_phi))  # (-180, 180]

        return {
            'r': r,
            'theta': theta,
            'phi': phi,
            'sin_phi': sin_phi,
            'cos_phi': cos_phi,
            'r_logits': r_logits,
            'theta_logits': theta_logits,
        }


# --- Internal Coordinate Decoder ---
class InternalCoordinateDecoder(nn.Module):
    """Transformer decoder for autoregressive internal coordinate generation.

    Architecture:
        1. Input embeddings (internal coords → d_model via CoordinateEmbedding)
        2. Positional encoding
        3. Stack of decoder layers with:
           - Causal self-attention (masked to prevent looking ahead)
           - Cross-attention to encoder output
           - Feedforward network
        4. Coordinate prediction head
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 512,
        r_min: float = 0.5,
        r_max: float = 3.0,
        theta_min: float = 0.0,
        theta_max: float = 180.0,
        phi_min: float = -180.0,
        phi_max: float = 180.0
    ):
        """Initialize decoder.

        Args:
            d_model: Model dimension
            nhead: Number of attention heads
            num_decoder_layers: Number of decoder layers
            dim_feedforward: FFN dimension
            dropout: Dropout probability
            max_len: Maximum sequence length
            r_min: Minimum bond length (Angstroms)
            r_max: Maximum bond length (Angstroms)
            theta_min: Minimum bond angle (degrees)
            theta_max: Maximum bond angle (degrees)
            phi_min: Unused — kept for API compatibility (phi uses atan2, no bounds needed)
            phi_max: Unused — kept for API compatibility
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_decoder_layers = num_decoder_layers

        # Coordinate embedding: three separate streams with sin/cos for phi
        self.coord_embedding = CoordinateEmbedding(d_model)
        self.pos_enc = LearnedPositionalEncoding(d_model, max_len)

        # Decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)

        # Coordinate prediction head
        self.coord_head = CoordinatePredictionHead(
            d_model=d_model,
            r_min=r_min,
            r_max=r_max,
            theta_min=theta_min,
            theta_max=theta_max,
        )

    def generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask to prevent attending to future positions.

        Args:
            seq_len: Sequence length
            device: Device for tensor

        Returns:
            Causal mask (seq_len, seq_len) where True = masked position
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(
        self,
        tgt_coords: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with teacher forcing.

        Args:
            tgt_coords: Target internal coordinates (batch_size, seq_len, 3)
                        Format: [r, theta, phi] per position
            encoder_output: Encoder output (batch_size, src_len, d_model)
            tgt_mask: Causal mask for target (seq_len, seq_len)
            tgt_key_padding_mask: Padding mask for target (batch_size, seq_len)
                                  True = padding position
            memory_key_padding_mask: Padding mask for encoder output (batch_size, src_len)
                                     True = padding position

        Returns:
            Dictionary with predicted coordinates (see CoordinatePredictionHead)
        """
        batch_size, seq_len, _ = tgt_coords.shape

        # Embed coordinates
        x = self.coord_embedding(tgt_coords)  # (batch_size, seq_len, d_model)
        x = self.pos_enc(x)

        # Generate causal mask if not provided
        if tgt_mask is None:
            tgt_mask = self.generate_causal_mask(seq_len, x.device)

        # Decoder forward pass
        decoder_output = self.decoder(
            tgt=x,
            memory=encoder_output,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )

        # Predict coordinates
        predictions = self.coord_head(decoder_output)

        return predictions


# --- Encoder-Decoder Transformer ---
class EncoderDecoderTransformer(nn.Module):
    """Complete encoder-decoder transformer for SMILES/SELFIES → Internal Coordinates.

    Architecture:
        Encoder: SMILES/SELFIES → Latent representation
        Decoder: Latent + partial coords → Next coordinate (autoregressive)
    """

    def __init__(
        self,
        vocab_size: int,
        pad_idx: int = 0,
        bos_idx: int = 2,
        eos_idx: int = 3,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_len: int = 512,
        r_min: float = 0.5,
        r_max: float = 3.0,
        theta_min: float = 0.0,
        theta_max: float = 180.0,
        phi_min: float = -180.0,
        phi_max: float = 180.0
    ):
        """Initialize encoder-decoder model.

        Args:
            vocab_size: Size of SMILES/SELFIES vocabulary
            pad_idx: Padding token index
            bos_idx: Beginning-of-sequence token index
            eos_idx: End-of-sequence token index
            d_model: Model dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dim_feedforward: FFN dimension
            dropout: Dropout probability
            max_len: Maximum sequence length
            r_min: Minimum bond length (Angstroms)
            r_max: Maximum bond length (Angstroms)
            theta_min: Minimum bond angle (degrees)
            theta_max: Maximum bond angle (degrees)
            phi_min: Minimum dihedral angle (degrees)
            phi_max: Maximum dihedral angle (degrees)
        """
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx

        # Encoder: SMILES/SELFIES tokenization
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc = LearnedPositionalEncoding(d_model, max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)

        # Decoder: Internal coordinates
        self.decoder = InternalCoordinateDecoder(
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            r_min=r_min,
            r_max=r_max,
            theta_min=theta_min,
            theta_max=theta_max,
            phi_min=phi_min,
            phi_max=phi_max
        )

    def encode(
        self,
        src_tokens: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode SMILES/SELFIES sequence.

        Args:
            src_tokens: Input tokens (batch_size, src_len)
            src_padding_mask: Padding mask (batch_size, src_len)
                             True = padding, False = valid token

        Returns:
            Encoder output (batch_size, src_len, d_model)
        """
        # Embed tokens
        x = self.token_emb(src_tokens)
        x = self.pos_enc(x)

        # Encode
        encoder_output = self.encoder(x, src_key_padding_mask=src_padding_mask)

        return encoder_output

    def decode(
        self,
        tgt_coords: torch.Tensor,
        encoder_output: torch.Tensor,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        src_padding_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Decode internal coordinates autoregressively.

        Args:
            tgt_coords: Target coordinates (batch_size, tgt_len, 3)
            encoder_output: Encoder output (batch_size, src_len, d_model)
            tgt_padding_mask: Padding mask for target (batch_size, tgt_len)
            src_padding_mask: Padding mask for source (batch_size, src_len)

        Returns:
            Predicted coordinates (see CoordinatePredictionHead)
        """
        return self.decoder(
            tgt_coords=tgt_coords,
            encoder_output=encoder_output,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask
        )

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_coords: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass (training with teacher forcing).

        Args:
            src_tokens: Source tokens (batch_size, src_len)
            tgt_coords: Target coordinates (batch_size, tgt_len, 3)
            src_padding_mask: Source padding mask (batch_size, src_len)
            tgt_padding_mask: Target padding mask (batch_size, tgt_len)

        Returns:
            Predicted coordinates
        """
        # Encode
        encoder_output = self.encode(src_tokens, src_padding_mask)

        # Decode
        predictions = self.decode(
            tgt_coords,
            encoder_output,
            tgt_padding_mask,
            src_padding_mask
        )

        return predictions

    @torch.no_grad()
    def generate(
        self,
        src_tokens: torch.Tensor,
        max_atoms: int = 100,
        src_padding_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively generate internal coordinates.

        Args:
            src_tokens: Source tokens (batch_size, src_len)
            max_atoms: Maximum number of atoms to generate
            src_padding_mask: Source padding mask (batch_size, src_len)
            temperature: Sampling temperature (not used with deterministic coords)

        Returns:
            Tuple of:
                - Generated coordinates (batch_size, max_atoms, 3)
                - Valid mask (batch_size, max_atoms) - True = valid atom
        """
        self.eval()
        batch_size = src_tokens.size(0)
        device = src_tokens.device

        # Encode input sequence
        encoder_output = self.encode(src_tokens, src_padding_mask)

        # Initialize with <BOS> token (zeros for coordinates)
        generated_coords = torch.zeros(batch_size, 1, 3, device=device)

        # Generate atom by atom
        for step in range(max_atoms - 1):
            # Predict next coordinate
            predictions = self.decode(
                generated_coords,
                encoder_output,
                src_padding_mask=src_padding_mask
            )

            # Get predictions for the last position
            next_r = predictions['r'][:, -1]  # (batch_size,)
            next_theta = predictions['theta'][:, -1]
            next_phi = predictions['phi'][:, -1]

            # Stack into coordinate vector
            next_coord = torch.stack([next_r, next_theta, next_phi], dim=-1)  # (batch_size, 3)

            # Append to sequence
            generated_coords = torch.cat([
                generated_coords,
                next_coord.unsqueeze(1)
            ], dim=1)

        # Create validity mask (all True for now - can add <EOS> detection later)
        valid_mask = torch.ones(batch_size, max_atoms, dtype=torch.bool, device=device)

        return generated_coords, valid_mask
