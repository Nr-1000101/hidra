"""Autoregressive generation with a key/value cache: `model.generate` in O(N) decoder row-passes instead of O(N^2).

`InternalCoordsTransformer.generate` re-runs the whole decoder over all N atom rows at every one of the N steps (the
prediction for atom i only needs row i). `cached_generate` computes row i alone through every pre-LN decoder layer from the
layers' own submodules:

    x_i = step embedding of atom i (the full step embedding is row-wise, so row i is exact)
    per layer:  x_i += self-attention(norm1(x_i) -> keys / values of rows 0..i, cached as they are produced)
                x_i += cross-attention(norm2(x_i) -> keys / values of the encoder memory, projected once)
                x_i += linear2(gelu(linear1(norm3(x_i))))
    head(final_norm(x_i)) -> point estimate or sample, exactly as `generate` (same calls, same random stream)

The graph attention bias enters as the query row of the layer's bias mask (key padding and causality are folded into it),
LoRA adapters through `parametrize.cached()`. Training never imports this module (models are unchanged; round 17 D-140).
The result equals `generate` up to floating-point rounding (tests.TestDecoderVariants), which a von Mises point estimate
(a grid mode search) can turn into a shift of one grid step (~0.03 deg seen in a test); under bf16 autocast the two paths
round differently, so compare models only at the same setting (`kv_cache` is recorded by evaluate.py generate).
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import InternalCoordsTransformer, input_coord_mask, place_step, shift_right  # noqa: E402


def _heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """(B, M, d) -> (B, H, M, d / H)."""
    batch, m, d = x.shape
    return x.view(batch, m, n_heads, d // n_heads).transpose(1, 2)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, out_proj: torch.nn.Linear) -> torch.Tensor:
    """softmax(q k^T / sqrt(d_h) + bias) v, heads merged and projected; q (B, H, 1, d_h), k / v (B, H, M, d_h), bias (B, H, 1, M)."""
    # scores in float32 (as SDPA keeps them) even under bf16 autocast: rounded logits would compound along the chain
    scores = q.float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias.float()
    out = torch.softmax(scores, dim=-1).to(v.dtype) @ v  # (B, H, 1, d_h)
    batch, heads, _, dh = out.shape
    return out_proj(out.transpose(1, 2).reshape(batch, 1, heads * dh))


@torch.no_grad()
def cached_generate(
    model: InternalCoordsTransformer,
    batch: Dict[str, torch.Tensor],
    decoding: str = "point",
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
    sample_bond_geometry: bool = False,
) -> torch.Tensor:
    """`model.generate` with a key/value cache (same arguments, same output up to rounding).

    Args:
        model: an InternalCoordsTransformer (pre-LN decoder layers, any head, graph bias, conditioning, LoRA).
        batch, decoding, temperature, generator, sample_bond_geometry: as `InternalCoordsTransformer.generate`.
    Returns:
        (B, N, 3) float32 [r (A), theta (deg), phi (deg)], zero where undefined.
    Raises:
        ValueError: unknown decoding, temperature <= 0 with "sample", a model in training mode, a post-LN decoder layer,
            or graph bias without `atom_hops`.
    """
    if decoding not in ("point", "sample"):
        raise ValueError(f"decoding must be 'point' or 'sample', got {decoding!r}")
    if decoding == "sample" and temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if model.training:
        raise ValueError("cached generation skips dropout: call model.eval() first")
    layers = model.decoder.layers
    if not all(layer.norm_first for layer in layers):
        raise ValueError("cached generation implements pre-LN (norm_first) decoder layers only")
    if model.decoder_graph_bias is not None and "atom_hops" not in batch:
        raise ValueError("graph_bias needs batch['atom_hops'] (dataset graph_max_hop)")
    memory = model.encode(batch)
    batch_size, n_atoms = batch["atomic_numbers"].shape
    d = memory.shape[-1]
    n_heads = layers[0].self_attn.num_heads
    device = memory.device
    generated = torch.zeros(batch_size, n_atoms, 3, device=device)
    positional_mask = input_coord_mask(batch["reference_mask"])
    positions = torch.zeros(batch_size, n_atoms, 3, device=device) if model.needs_positions else None
    decoder_condition = model.condition_terms(batch)[1]
    blocked = torch.finfo(torch.float32).min
    token_bias = torch.zeros(batch_size, 1, 1, memory.shape[1], device=device).masked_fill(~batch["token_mask"][:, None, None, :], blocked)
    atom_bias = torch.zeros(batch_size, 1, 1, n_atoms, device=device).masked_fill(~batch["atom_mask"][:, None, None, :], blocked)
    with parametrize.cached():
        cross = []  # per layer: keys and values of the memory, projected once
        for layer in layers:
            weight, bias = layer.multihead_attn.in_proj_weight, layer.multihead_attn.in_proj_bias
            k = F.linear(memory, weight[d : 2 * d], bias[d : 2 * d])
            v = F.linear(memory, weight[2 * d :], bias[2 * d :])
            cross.append((_heads(k, n_heads), _heads(v, n_heads)))
        graph = None
        if model.decoder_graph_bias is not None:  # (B * H, N, N) per layer, with key padding and causality as -inf
            graph = [mask.view(batch_size, n_heads, n_atoms, n_atoms) for mask in
                     model.decoder_graph_bias(batch["atom_hops"], batch["atom_mask"], causal=True)]
        keys = [torch.zeros(batch_size, n_heads, n_atoms, d // n_heads, device=device) for _ in layers]
        values = [torch.zeros_like(k) for k in keys]
        for i in range(n_atoms):
            prev, prev_mask = shift_right(generated, positional_mask)
            x = model.step_embedding(
                memory, batch["atomic_numbers"], batch["token_positions"], batch["hydrogen_rank"], batch["references"],
                batch["reference_mask"], prev, prev_mask, batch.get("hydrogen_count"), decoder_condition,
                batch.get("ring_anchor"), batch.get("ring_bonds_left"), positions,
            )[:, i : i + 1]
            for index, layer in enumerate(layers):
                q, k, v = F.linear(layer.norm1(x), layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, dim=-1)
                keys[index] = keys[index].to(k.dtype)
                values[index] = values[index].to(v.dtype)
                keys[index][:, :, i] = _heads(k, n_heads)[:, :, 0]
                values[index][:, :, i] = _heads(v, n_heads)[:, :, 0]
                row_bias = graph[index][:, :, i : i + 1, : i + 1] if graph is not None else atom_bias[..., : i + 1]
                x = x + _attend(_heads(q, n_heads), keys[index][:, :, : i + 1], values[index][:, :, : i + 1],
                                row_bias, layer.self_attn.out_proj)
                weight, bias = layer.multihead_attn.in_proj_weight, layer.multihead_attn.in_proj_bias
                q = F.linear(layer.norm2(x), weight[:d], bias[:d])
                x = x + _attend(_heads(q, n_heads), *cross[index], token_bias, layer.multihead_attn.out_proj)
                x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
            out = model.head(model.final_norm(x))
            step_params = {key: value[:, 0] for key, value in out.items()}
            if decoding == "point":
                prediction = model.head.point_estimate(step_params)
            else:
                prediction = model.head.sample(step_params, temperature, generator, sample_bond_geometry)
            step = torch.stack([prediction["r"], prediction["theta"], prediction["phi"]], dim=-1)
            generated[:, i] = step * positional_mask[:, i].to(step.dtype)
            if positions is not None:  # as model.generate: positions for the ring targets / phi scans of later steps
                positions[:, i] = place_step(positions, generated.float(), batch["references"], i)
    return generated
