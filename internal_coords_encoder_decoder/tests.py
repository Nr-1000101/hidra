"""
Test suite for internal coordinate encoder-decoder model.

Tests cover:
- Tokenizers (SmilesTokenizer, SelfiesTokenizer, load_vocab)
- CoordinateEmbedding, CoordinatePredictionHead
- InternalCoordinateDecoder, EncoderDecoderTransformer
- collate_zmatrix_batch (padding mask convention)
- compute_position_mask, compute_zmatrix_loss
- Training/evaluation loops (teacher forcing shift, smoke tests)
- EarlyStoppingMonitor (construction, interface, behaviour)
- LearnedPositionalEncoding
- Metrics (classification_accuracy, MAE, circular loss, FocalLoss)
- Internal coordinate generation and reconstruction (generate_internal_coords.py)

Usage:
    python tests.py                                # run all
    python tests.py TestEarlyStoppingMonitor       # run one class
"""

import json
import os
import tempfile
import unittest

import h5py
import numpy as np
import torch
import torch.nn as nn

# --- Model imports ---
from decoder_model import (
    CoordinateEmbedding,
    CoordinatePredictionHead,
    InternalCoordinateDecoder,
    EncoderDecoderTransformer,
)
from model_components import LearnedPositionalEncoding
from tokenizers import SmilesTokenizer, SelfiesTokenizer, load_vocab
from dataset import collate_zmatrix_batch
from training import (
    compute_position_mask,
    compute_zmatrix_loss,
    train_one_epoch,
    evaluate,
)
from early_stopping import EarlyStoppingMonitor
from metrics import (
    classification_accuracy,
    compute_mae,
    circular_mse_loss,
    circular_mae_loss,
    FocalLoss,
)

try:
    from generate_internal_coords import (
        map_hdf5_to_rdkit_order,
        coords_to_internal,
        internal_to_coords,
        calculate_distance,
        calculate_angle,
        calculate_dihedral,
        get_reference_atoms_bonded,
        RDKIT_AVAILABLE,
    )
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: generate_internal_coords module not available")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_smiles_vocab_file(path=None):
    """Write a minimal SMILES vocabulary JSON and return the file path."""
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>",
              "C", "c", "O", "N", "n", "S", "F", "Cl",
              "=", "#", "(", ")", "[", "]", "+", "-",
              "1", "2", "3", "@", "@@", "/", "\\", "."]
    tok2id = {t: i for i, t in enumerate(tokens)}
    id2tok = {str(i): t for i, t in enumerate(tokens)}
    vocab = {"tokens": tokens, "token_to_id": tok2id, "id_to_token": id2tok}
    if path is None:
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        path = f.name
    else:
        f = open(path, "w")
    json.dump(vocab, f)
    f.flush()
    f.close()
    return path


def _make_selfies_vocab_file():
    """Write a minimal SELFIES vocabulary JSON and return the file path."""
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>",
              "[C]", "[O]", "[N]", "[S]", "[Branch1]",
              "[=Branch1]", "[Ring1]", "[=C]", "[=O]"]
    tok2id = {t: i for i, t in enumerate(tokens)}
    id2tok = {str(i): t for i, t in enumerate(tokens)}
    vocab = {"tokens": tokens, "token_to_id": tok2id, "id_to_token": id2tok}
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(vocab, f)
    f.flush()
    f.close()
    return f.name


def _make_collate_sample(n_tokens: int, n_atoms: int):
    """Create a minimal fake H5ZMatrixDataset sample dict."""
    return {
        "tokens": torch.randint(4, 100, (n_tokens,)),
        "zmatrix": torch.randn(n_atoms, 3),
        "references": torch.randint(0, max(n_atoms, 1), (n_atoms, 3)),
        "n_atoms": n_atoms,
        "smiles": "CCO",
        "selfies": "[C][C][O]",
        "atoms": "C|C|O",
    }


def _make_fake_batch(batch_size=2, src_len=15, max_atoms=8):
    """Create a minimal fake batch dict for training/evaluation loops."""
    n_atoms = torch.tensor([6, 4][:batch_size])
    tgt_coords = torch.randn(batch_size, max_atoms, 3)
    tgt_coords[:, 0, :] = 0.0  # BOS slot

    # Correct mask convention: True=padding, False=valid
    src_mask = torch.ones(batch_size, src_len, dtype=torch.bool)
    src_mask[:, :12] = False
    tgt_mask = torch.ones(batch_size, max_atoms, dtype=torch.bool)
    for i, n in enumerate(n_atoms):
        tgt_mask[i, :n] = False

    return {
        "src_tokens": torch.randint(4, 100, (batch_size, src_len)),
        "src_mask": src_mask,
        "tgt_coords": tgt_coords,
        "tgt_mask": tgt_mask,
        "n_atoms": n_atoms,
    }


# ---------------------------------------------------------------------------
# Vocabulary loading
# ---------------------------------------------------------------------------

class TestVocabLoading(unittest.TestCase):
    """Test load_vocab utility."""

    def setUp(self):
        self.vocab_path = _make_smiles_vocab_file()

    def tearDown(self):
        os.unlink(self.vocab_path)

    def test_returns_three_items(self):
        tokens, tok2id, id2tok = load_vocab(self.vocab_path)
        self.assertIsInstance(tokens, list)
        self.assertIsInstance(tok2id, dict)
        self.assertIsInstance(id2tok, dict)

    def test_special_tokens_present(self):
        _, tok2id, _ = load_vocab(self.vocab_path)
        for sp in ("<pad>", "<unk>", "<bos>", "<eos>"):
            self.assertIn(sp, tok2id)

    def test_id_to_token_keys_are_int(self):
        """load_vocab must convert JSON string keys to ints."""
        _, _, id2tok = load_vocab(self.vocab_path)
        for k in id2tok:
            self.assertIsInstance(k, int)

    def test_roundtrip_consistency(self):
        tokens, tok2id, id2tok = load_vocab(self.vocab_path)
        for tok, idx in tok2id.items():
            self.assertEqual(id2tok[idx], tok)


# ---------------------------------------------------------------------------
# SMILES tokenizer
# ---------------------------------------------------------------------------

class TestSmilesTokenizer(unittest.TestCase):
    """Test SmilesTokenizer, including the max_len bug fix."""

    def setUp(self):
        self.vocab_path = _make_smiles_vocab_file()
        self.tok = SmilesTokenizer(self.vocab_path)

    def tearDown(self):
        os.unlink(self.vocab_path)

    def test_encode_basic_adds_special_tokens(self):
        ids = self.tok.encode("CCO")
        self.assertEqual(ids[0], self.tok.token_to_id["<bos>"])
        self.assertEqual(ids[-1], self.tok.token_to_id["<eos>"])

    def test_encode_no_special_tokens(self):
        ids = self.tok.encode("CCO", add_special=False)
        bos = self.tok.token_to_id["<bos>"]
        eos = self.tok.token_to_id["<eos>"]
        self.assertNotEqual(ids[0], bos)
        self.assertNotEqual(ids[-1], eos)

    def test_encode_returns_list_of_ints(self):
        ids = self.tok.encode("CC=O")
        self.assertIsInstance(ids, list)
        self.assertTrue(all(isinstance(i, int) for i in ids))

    def test_max_len_truncation(self):
        """Regression: tokenizers lacked max_len param, crashing dataset.__getitem__."""
        long_smiles = "CCCCCCCCCCCCCCCCCCCC"  # 20 carbons
        max_len = 8
        ids = self.tok.encode(long_smiles, max_len=max_len)
        self.assertLessEqual(len(ids), max_len)
        # BOS and EOS should still be present
        self.assertEqual(ids[0], self.tok.token_to_id["<bos>"])
        self.assertEqual(ids[-1], self.tok.token_to_id["<eos>"])

    def test_max_len_no_special(self):
        ids = self.tok.encode("CCCCCCCCCC", add_special=False, max_len=5)
        self.assertLessEqual(len(ids), 5)

    def test_max_len_none_does_not_truncate(self):
        """When max_len=None, long sequences are NOT truncated."""
        long_smiles = "CCCCCCCCCCCCCCCCCCCC"
        ids_full = self.tok.encode(long_smiles)
        ids_none = self.tok.encode(long_smiles, max_len=None)
        self.assertEqual(ids_full, ids_none)

    def test_unknown_token_maps_to_unk(self):
        unk_id = self.tok.token_to_id["<unk>"]
        # [Fe] is a valid SMILES bracket token not in our minimal vocab
        ids = self.tok.encode("[Fe]", add_special=False)
        self.assertIn(unk_id, ids)

    def test_vocab_size(self):
        self.assertEqual(self.tok.vocab_size, len(self.tok.tokens))


# ---------------------------------------------------------------------------
# SELFIES tokenizer
# ---------------------------------------------------------------------------

class TestSelfiesTokenizer(unittest.TestCase):
    """Test SelfiesTokenizer, including the max_len bug fix."""

    def setUp(self):
        self.vocab_path = _make_selfies_vocab_file()
        self.tok = SelfiesTokenizer(self.vocab_path)

    def tearDown(self):
        os.unlink(self.vocab_path)

    def test_encode_adds_special_tokens(self):
        ids = self.tok.encode("[C][C][O]")
        self.assertEqual(ids[0], self.tok.token_to_id["<bos>"])
        self.assertEqual(ids[-1], self.tok.token_to_id["<eos>"])

    def test_encode_no_special_tokens(self):
        ids = self.tok.encode("[C][O]", add_special=False)
        bos = self.tok.token_to_id["<bos>"]
        eos = self.tok.token_to_id["<eos>"]
        self.assertNotEqual(ids[0], bos)
        self.assertNotEqual(ids[-1], eos)

    def test_max_len_truncation(self):
        """Regression: selfies tokenizer also lacked max_len param."""
        long_selfies = "[C]" * 30
        max_len = 8
        ids = self.tok.encode(long_selfies, max_len=max_len)
        self.assertLessEqual(len(ids), max_len)
        self.assertEqual(ids[0], self.tok.token_to_id["<bos>"])
        self.assertEqual(ids[-1], self.tok.token_to_id["<eos>"])

    def test_vocab_size(self):
        self.assertEqual(self.tok.vocab_size, len(self.tok.tokens))


# ---------------------------------------------------------------------------
# CoordinateEmbedding
# ---------------------------------------------------------------------------

class TestCoordinateEmbedding(unittest.TestCase):
    """Test separate-stream coordinate embedding with sin/cos phi."""

    def setUp(self):
        self.d_model = 512
        self.emb = CoordinateEmbedding(d_model=self.d_model)

    def test_output_shape(self):
        batch, seq = 4, 10
        coords = torch.randn(batch, seq, 3)
        out = self.emb(coords)
        self.assertEqual(out.shape, (batch, seq, self.d_model))

    def test_output_dimension_sums_to_d_model(self):
        """d_r + d_theta + d_phi must equal d_model exactly."""
        coords = torch.zeros(1, 1, 3)
        out = self.emb(coords)
        self.assertEqual(out.shape[-1], self.d_model)

    def test_phi_boundary_continuity(self):
        """±179° should produce far more similar embeddings than ±90°.

        This tests the sin/cos circular encoding: values near ±180° must be
        close in embedding space, not distant as a raw linear encoding would make them.
        """
        def embed(phi_deg):
            c = torch.tensor([[[1.5, 109.0, float(phi_deg)]]])
            with torch.no_grad():
                return self.emb(c)

        dist_boundary = (embed(179) - embed(-179)).norm().item()
        dist_opposite = (embed(90) - embed(-90)).norm().item()

        self.assertLess(dist_boundary, dist_opposite,
            f"±179° dist={dist_boundary:.4f} should be < ±90° dist={dist_opposite:.4f}")

    def test_gradient_flow(self):
        coords = torch.randn(2, 5, 3, requires_grad=True)
        out = self.emb(coords)
        out.sum().backward()
        self.assertIsNotNone(coords.grad)
        self.assertTrue(torch.any(coords.grad != 0))


# ---------------------------------------------------------------------------
# CoordinatePredictionHead
# ---------------------------------------------------------------------------

class TestCoordinatePredictionHead(unittest.TestCase):
    """Test coordinate prediction head with sigmoid scaling and sin/cos phi."""

    def setUp(self):
        self.head = CoordinatePredictionHead(
            d_model=512, r_min=0.5, r_max=3.0,
            theta_min=0.0, theta_max=180.0,
        )

    def test_output_shapes(self):
        batch, seq = 4, 10
        x = torch.randn(batch, seq, 512)
        pred = self.head(x)
        for key in ("r", "theta", "phi", "sin_phi", "cos_phi"):
            self.assertIn(key, pred)
            self.assertEqual(pred[key].shape, (batch, seq))

    def test_r_range(self):
        x = torch.randn(8, 20, 512)
        pred = self.head(x)
        self.assertTrue(torch.all(pred["r"] >= 0.5))
        self.assertTrue(torch.all(pred["r"] <= 3.0))

    def test_theta_range(self):
        x = torch.randn(8, 20, 512)
        pred = self.head(x)
        self.assertTrue(torch.all(pred["theta"] >= 0.0))
        self.assertTrue(torch.all(pred["theta"] <= 180.0))

    def test_phi_range(self):
        """phi via atan2 must be in (-180, 180]."""
        x = torch.randn(8, 20, 512)
        pred = self.head(x)
        self.assertTrue(torch.all(pred["phi"] >= -180.0))
        self.assertTrue(torch.all(pred["phi"] <= 180.0))

    def test_extreme_inputs_stay_in_range(self):
        for val in (100.0, -100.0):
            x = torch.ones(2, 5, 512) * val
            pred = self.head(x)
            self.assertTrue(torch.all(pred["r"] >= 0.5))
            self.assertTrue(torch.all(pred["r"] <= 3.0))
            self.assertTrue(torch.all(pred["theta"] >= 0.0))
            self.assertTrue(torch.all(pred["theta"] <= 180.0))

    def test_gradient_flow(self):
        x = torch.randn(4, 10, 512, requires_grad=True)
        pred = self.head(x)
        (pred["r"].sum() + pred["theta"].sum() + pred["phi"].sum()).backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.any(x.grad != 0))


# ---------------------------------------------------------------------------
# collate_zmatrix_batch — padding mask convention
# ---------------------------------------------------------------------------

class TestCollateZMatrixBatch(unittest.TestCase):
    """Test collate function: shapes and PyTorch padding mask convention."""

    def test_mask_convention_true_means_padding(self):
        """Regression: masks were True=valid; PyTorch expects True=padding."""
        samples = [
            _make_collate_sample(n_tokens=10, n_atoms=5),
            _make_collate_sample(n_tokens=7,  n_atoms=3),
            _make_collate_sample(n_tokens=15, n_atoms=8),
        ]
        batch = collate_zmatrix_batch(samples)
        src_mask = batch["src_mask"]
        tgt_mask = batch["tgt_mask"]

        max_tok = max(len(s["tokens"]) for s in samples)
        max_atm = max(s["n_atoms"] for s in samples)

        for i, s in enumerate(samples):
            n_tok = len(s["tokens"])
            n_atm = s["n_atoms"]
            # Valid positions: False (not masked out)
            self.assertTrue(torch.all(~src_mask[i, :n_tok]),
                f"Sample {i}: valid src positions should be False")
            self.assertTrue(torch.all(~tgt_mask[i, :n_atm]),
                f"Sample {i}: valid tgt positions should be False")
            # Padding positions: True (masked out)
            if n_tok < max_tok:
                self.assertTrue(torch.all(src_mask[i, n_tok:]),
                    f"Sample {i}: padding src positions should be True")
            if n_atm < max_atm:
                self.assertTrue(torch.all(tgt_mask[i, n_atm:]),
                    f"Sample {i}: padding tgt positions should be True")

    def test_no_padding_single_sample(self):
        """Single sample: all positions valid → all mask values False."""
        batch = collate_zmatrix_batch([_make_collate_sample(8, 4)])
        self.assertTrue(torch.all(~batch["src_mask"]))
        self.assertTrue(torch.all(~batch["tgt_mask"]))

    def test_output_shapes(self):
        samples = [
            _make_collate_sample(10, 5),
            _make_collate_sample(12, 8),
        ]
        batch = collate_zmatrix_batch(samples)
        self.assertEqual(batch["src_tokens"].shape, (2, 12))
        self.assertEqual(batch["src_mask"].shape,   (2, 12))
        self.assertEqual(batch["tgt_coords"].shape, (2, 8, 3))
        self.assertEqual(batch["tgt_mask"].shape,   (2, 8))
        self.assertEqual(batch["references"].shape, (2, 8, 3))
        self.assertEqual(batch["n_atoms"].shape,    (2,))

    def test_token_values_are_preserved(self):
        """Token IDs in padded tensor must match original sample tokens."""
        s = _make_collate_sample(6, 3)
        batch = collate_zmatrix_batch([s])
        self.assertTrue(torch.all(batch["src_tokens"][0, :6] == s["tokens"]))

    def test_mask_dtype_is_bool(self):
        batch = collate_zmatrix_batch([_make_collate_sample(5, 3)])
        self.assertEqual(batch["src_mask"].dtype, torch.bool)
        self.assertEqual(batch["tgt_mask"].dtype, torch.bool)


# ---------------------------------------------------------------------------
# compute_position_mask
# ---------------------------------------------------------------------------

class TestComputePositionMask(unittest.TestCase):
    """Test position-based Z-matrix validity mask."""

    def _mask(self, n_atoms_list, max_atoms=15):
        return compute_position_mask(
            torch.tensor(n_atoms_list), max_atoms, torch.device("cpu")
        )

    def test_bos_position_all_invalid(self):
        """Position 0 (BOS) must have no valid coordinates."""
        mask = self._mask([5])
        self.assertFalse(torch.any(mask[0, 0, :]))

    def test_atom1_only_r_valid(self):
        mask = self._mask([5])
        self.assertTrue(mask[0, 1, 0])    # r
        self.assertFalse(mask[0, 1, 1])   # theta
        self.assertFalse(mask[0, 1, 2])   # phi

    def test_atom2_r_and_theta_valid(self):
        mask = self._mask([5])
        self.assertTrue(mask[0, 2, 0])
        self.assertTrue(mask[0, 2, 1])
        self.assertFalse(mask[0, 2, 2])

    def test_atom3_plus_all_valid(self):
        mask = self._mask([10])
        for pos in range(3, 10):
            self.assertTrue(mask[0, pos, 0], f"r invalid at pos {pos}")
            self.assertTrue(mask[0, pos, 1], f"theta invalid at pos {pos}")
            self.assertTrue(mask[0, pos, 2], f"phi invalid at pos {pos}")

    def test_padding_positions_all_invalid(self):
        mask = self._mask([4])
        self.assertFalse(torch.any(mask[0, 4:, :]))

    def test_batch_correctness(self):
        """Different n_atoms per sample must produce independent masks."""
        mask = self._mask([3, 6, 2])
        # Sample 0 (n=3): phi never valid (need atom index ≥ 3)
        self.assertFalse(torch.any(mask[0, :, 2]))
        # Sample 1 (n=6): phi valid at positions 3–5
        self.assertTrue(torch.any(mask[1, :, 2]))
        # Sample 2 (n=2): only r at position 1
        self.assertTrue(mask[2, 1, 0])
        self.assertFalse(torch.any(mask[2, :, 1]))

    def test_output_shape(self):
        mask = self._mask([5, 8], max_atoms=12)
        self.assertEqual(mask.shape, (2, 12, 3))
        self.assertEqual(mask.dtype, torch.bool)


# ---------------------------------------------------------------------------
# compute_zmatrix_loss
# ---------------------------------------------------------------------------

class TestComputeZMatrixLoss(unittest.TestCase):
    """Test Z-matrix loss function."""

    def _preds(self, batch, seq, r=None, theta=None, sin_phi=None, cos_phi=None):
        r       = r       if r       is not None else torch.rand(batch, seq)
        theta   = theta   if theta   is not None else torch.rand(batch, seq) * 180
        sp      = sin_phi if sin_phi is not None else torch.rand(batch, seq)
        cp      = cos_phi if cos_phi is not None else torch.rand(batch, seq)
        phi     = torch.rad2deg(torch.atan2(sp, cp))
        return {"r": r, "theta": theta, "phi": phi, "sin_phi": sp, "cos_phi": cp}

    def test_output_keys(self):
        pred = self._preds(4, 10)
        tgt  = torch.randn(4, 10, 3)
        vmask = torch.ones(4, 10, 3, dtype=torch.bool)
        result = compute_zmatrix_loss(pred, tgt, vmask)
        for k in ("loss", "loss_r", "loss_theta", "loss_phi",
                  "mae_r", "mae_theta", "mae_phi"):
            self.assertIn(k, result)

    def test_perfect_prediction_zero_loss(self):
        """Identical predictions and targets must give near-zero loss."""
        batch, seq = 4, 10
        r     = torch.rand(batch, seq) * 2 + 0.5
        theta = torch.rand(batch, seq) * 180
        phi   = torch.rand(batch, seq) * 360 - 180
        pred = {
            "r":        r.clone(),
            "theta":    theta.clone(),
            "phi":      phi.clone(),
            "sin_phi":  torch.sin(torch.deg2rad(phi)),
            "cos_phi":  torch.cos(torch.deg2rad(phi)),
        }
        tgt = torch.stack([r, theta, phi], dim=-1)
        vmask = torch.ones(batch, seq, 3, dtype=torch.bool)
        result = compute_zmatrix_loss(pred, tgt, vmask)
        self.assertAlmostEqual(result["loss_r"],     0.0, places=4)
        self.assertAlmostEqual(result["loss_theta"], 0.0, places=4)
        self.assertAlmostEqual(result["loss_phi"],   0.0, places=4)

    def test_masking_ignores_invalid_positions(self):
        """Extreme values at masked positions must not affect the loss."""
        batch, seq = 2, 8
        vmask = torch.zeros(batch, seq, 3, dtype=torch.bool)
        vmask[:, :3, :] = True   # only first 3 positions are valid

        pred = self._preds(batch, seq)
        tgt  = torch.randn(batch, seq, 3)
        # Extreme values in masked region
        pred["r"][:, 3:] = 1e6
        tgt[:, 3:, 0] = -1e6

        result = compute_zmatrix_loss(pred, tgt, vmask)
        self.assertTrue(np.isfinite(result["loss_r"]))
        self.assertTrue(np.isfinite(result["loss_theta"]))

    def test_phi_circular_loss_handles_wraparound(self):
        """sin/cos loss must treat +179° and -179° as nearly identical."""
        batch, seq = 2, 5
        vmask = torch.ones(batch, seq, 3, dtype=torch.bool)
        target_phi = torch.full((batch, seq), 179.0)
        pred_phi   = torch.full((batch, seq), -179.0)
        pred = {
            "r":        torch.rand(batch, seq),
            "theta":    torch.rand(batch, seq) * 180,
            "phi":      pred_phi,
            "sin_phi":  torch.sin(torch.deg2rad(pred_phi)),
            "cos_phi":  torch.cos(torch.deg2rad(pred_phi)),
        }
        tgt = torch.zeros(batch, seq, 3)
        tgt[:, :, 2] = target_phi
        result = compute_zmatrix_loss(pred, tgt, vmask)
        self.assertLess(result["loss_phi"], 0.01,
            "sin/cos MSE for ±179° should be near zero")

    def test_all_masked_near_zero_loss(self):
        vmask = torch.zeros(2, 8, 3, dtype=torch.bool)
        pred  = self._preds(2, 8)
        tgt   = torch.randn(2, 8, 3)
        result = compute_zmatrix_loss(pred, tgt, vmask)
        self.assertAlmostEqual(result["loss_r"],   0.0, places=5)
        self.assertAlmostEqual(result["loss_theta"], 0.0, places=5)

    def test_loss_is_differentiable(self):
        """Loss tensor must support backpropagation."""
        r     = torch.rand(4, 10, requires_grad=True)
        sp    = torch.rand(4, 10, requires_grad=True)
        cp    = torch.rand(4, 10, requires_grad=True)
        pred  = {"r": r, "theta": torch.rand(4, 10),
                 "phi": torch.rand(4, 10),
                 "sin_phi": sp, "cos_phi": cp}
        vmask = torch.ones(4, 10, 3, dtype=torch.bool)
        result = compute_zmatrix_loss(pred, torch.randn(4, 10, 3), vmask)
        result["loss"].backward()
        self.assertIsNotNone(r.grad)
        self.assertIsNotNone(sp.grad)

    def test_theta_loss_in_radians_scale(self):
        """Regression: theta loss must be in radians² not degrees².

        A 90° theta error should give loss_theta ≈ (π/2)² ≈ 2.47 (rad²),
        NOT 8100 (deg²).  Without this fix theta dominates the total loss by
        ~100×, leaving phi with <1% of gradient signal.
        """
        batch, seq = 2, 5
        vmask = torch.ones(batch, seq, 3, dtype=torch.bool)
        pred = {
            "r":        torch.ones(batch, seq),
            "theta":    torch.zeros(batch, seq),          # predict 0°
            "phi":      torch.zeros(batch, seq),
            "sin_phi":  torch.zeros(batch, seq),
            "cos_phi":  torch.ones(batch, seq),
        }
        tgt = torch.zeros(batch, seq, 3)
        tgt[:, :, 1] = 90.0  # target theta = 90°

        result = compute_zmatrix_loss(pred, tgt, vmask)
        expected = (np.pi / 2) ** 2  # ≈ 2.467 rad²
        self.assertAlmostEqual(result["loss_theta"], expected, places=3,
            msg=f"loss_theta should be {expected:.3f} rad² for a 90° error, "
                f"not ~8100 deg²")
        self.assertLess(result["loss_theta"], 100,
            "loss_theta must be in radians² (< 100), not degrees² (~8100)")

    def test_phi_mae_wraparound_negative(self):
        """Regression: phi MAE must wrap correctly for negative differences.

        torch.fmod has C semantics (sign follows dividend):
          fmod(-20, 360) = -20  →  -20 - 180 = -200  →  abs = 200° (WRONG)

        Python's % operator (torch.remainder) wraps toward zero-or-positive:
          -20 % 360 = 340  →  340 - 180 = 160° (CORRECT)

        Worst case: target=170°, pred=-170° → true circular diff = 20°.
        With fmod this was reported as 340°.
        """
        batch, seq = 1, 4
        vmask = torch.ones(batch, seq, 3, dtype=torch.bool)

        # pred phi = -170°, target phi = 170° → true circular diff = 20°
        pred_phi_deg = -170.0
        tgt_phi_deg  =  170.0
        # Back-calculate what sin/cos would be for pred_phi = -170°
        pred_phi_rad = np.radians(pred_phi_deg)
        # Use tanh-bounded values (post-fix model outputs)
        sin_val = float(np.tanh(np.sin(pred_phi_rad)))
        cos_val = float(np.tanh(np.cos(pred_phi_rad)))

        pred = {
            "r":       torch.ones(batch, seq),
            "theta":   torch.full((batch, seq), 90.0),
            "phi":     torch.full((batch, seq), pred_phi_deg),
            "sin_phi": torch.full((batch, seq), sin_val),
            "cos_phi": torch.full((batch, seq), cos_val),
        }
        tgt = torch.zeros(batch, seq, 3)
        tgt[:, :, 1] = 90.0
        tgt[:, :, 2] = tgt_phi_deg

        result = compute_zmatrix_loss(pred, tgt, vmask)
        # True circular difference is ≈ 20°; must be well below 180°
        self.assertLess(result["mae_phi"], 30.0,
            f"mae_phi should be ≈20° for pred=-170°/target=170°, got {result['mae_phi']:.1f}°")

    def test_sin_cos_phi_bounded_by_tanh(self):
        """Regression: CoordinatePredictionHead sin/cos outputs must be in [-1, 1].

        Unbounded sin/cos outputs (before tanh fix) could be >> 1, making
        the phi MSE loss enormous and causing catastrophic gradient explosion
        near peak OneCycleLR. With tanh applied, values are always in [-1, 1].
        """
        model = CoordinatePredictionHead(d_model=64)
        # Large input to provoke saturation
        x = torch.randn(8, 16, 64) * 10.0
        out = model(x)
        sin_out = out["sin_phi"]
        cos_out = out["cos_phi"]
        self.assertTrue((sin_out >= -1.0).all() and (sin_out <= 1.0).all(),
            f"sin_phi must be in [-1, 1]; got range [{sin_out.min():.3f}, {sin_out.max():.3f}]")
        self.assertTrue((cos_out >= -1.0).all() and (cos_out <= 1.0).all(),
            f"cos_phi must be in [-1, 1]; got range [{cos_out.min():.3f}, {cos_out.max():.3f}]")


# ---------------------------------------------------------------------------
# Teacher-forcing shift and training loop smoke tests
# ---------------------------------------------------------------------------

class _RecordingModel(EncoderDecoderTransformer):
    """Subclass that records the decoder-input shape passed by train_one_epoch."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_tgt_shape = None

    def forward(self, src_tokens, tgt_coords,
                src_padding_mask=None, tgt_padding_mask=None):
        self.last_tgt_shape = tgt_coords.shape
        return super().forward(src_tokens, tgt_coords,
                               src_padding_mask, tgt_padding_mask)


def _small_model(**kw):
    defaults = dict(vocab_size=100, pad_idx=0, bos_idx=2, eos_idx=3,
                    d_model=64, nhead=4, num_encoder_layers=2,
                    num_decoder_layers=2, dim_feedforward=128, dropout=0.0)
    defaults.update(kw)
    return EncoderDecoderTransformer(**defaults)


class TestTeacherForcingShift(unittest.TestCase):
    """Verify right-shifted teacher forcing in training and evaluation loops."""

    def test_decoder_receives_shifted_input(self):
        """train_one_epoch must pass tgt_coords[:, :-1, :] to the model.

        Regression: the model previously received the full target (length
        max_atoms), leaking ground truth at each position.  After the fix it
        receives max_atoms-1 positions.
        """
        model = _RecordingModel(
            vocab_size=100, pad_idx=0, bos_idx=2, eos_idx=3,
            d_model=64, nhead=4, num_encoder_layers=1,
            num_decoder_layers=1, dim_feedforward=64, dropout=0.0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch = _make_fake_batch(max_atoms=8)
        full_tgt_len = batch["tgt_coords"].shape[1]   # 8

        train_one_epoch(model=model, dataloader=[batch],
                        optimizer=optimizer,
                        device=torch.device("cpu"), bf16=False)

        self.assertEqual(model.last_tgt_shape[1], full_tgt_len - 1,
            "Decoder input should be max_atoms-1 (right-shifted)")

    def test_train_one_epoch_smoke(self):
        """train_one_epoch completes without error and returns finite metrics."""
        model    = _small_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        avg_loss, metrics = train_one_epoch(
            model=model,
            dataloader=[_make_fake_batch(), _make_fake_batch()],
            optimizer=optimizer,
            device=torch.device("cpu"), bf16=False,
        )
        self.assertIsInstance(avg_loss, float)
        self.assertTrue(np.isfinite(avg_loss))
        for k in ("loss_r", "loss_theta", "loss_phi", "mae_r", "mae_theta", "mae_phi"):
            self.assertIn(k, metrics)
            self.assertTrue(np.isfinite(metrics[k]), f"{k} is not finite")

    def test_evaluate_smoke(self):
        """evaluate completes without error and returns finite metrics."""
        model = _small_model()
        avg_loss, metrics = evaluate(
            model=model,
            dataloader=[_make_fake_batch(), _make_fake_batch()],
            device=torch.device("cpu"), bf16=False,
        )
        self.assertIsInstance(avg_loss, float)
        self.assertTrue(np.isfinite(avg_loss))

    def test_loss_target_length_matches_decoder_output(self):
        """The validity mask slice [:, 1:, :] must align with decoder output length."""
        batch = _make_fake_batch(max_atoms=8)
        n_atoms = batch["n_atoms"]
        max_atoms = batch["tgt_coords"].shape[1]    # 8
        full_mask = compute_position_mask(n_atoms, max_atoms, torch.device("cpu"))
        shifted   = full_mask[:, 1:, :]             # length 7 = max_atoms - 1

        # decoder_input = tgt_coords[:, :-1, :] has length max_atoms-1
        decoder_input = batch["tgt_coords"][:, :-1, :]
        self.assertEqual(decoder_input.shape[1], shifted.shape[1])


# ---------------------------------------------------------------------------
# EarlyStoppingMonitor
# ---------------------------------------------------------------------------

class TestEarlyStoppingMonitor(unittest.TestCase):
    """Test EarlyStoppingMonitor interface — covers three crash-level regressions."""

    # --- Regression: constructor accepted mode='min' which doesn't exist ---
    def test_construction_valid(self):
        m = EarlyStoppingMonitor(patience=5, min_delta=0.001)
        self.assertFalse(m.should_stop)

    def test_construction_mode_kwarg_raises(self):
        """Regression: transformer.py passed mode='min' → TypeError crash."""
        with self.assertRaises(TypeError):
            EarlyStoppingMonitor(patience=5, mode="min")

    # --- Regression: should_stop was called as a method → TypeError ---
    def test_should_stop_is_bool_attribute(self):
        """should_stop is an attribute, not a method."""
        m = EarlyStoppingMonitor(patience=5)
        self.assertIsInstance(m.should_stop, bool)

    def test_should_stop_called_as_method_raises(self):
        m = EarlyStoppingMonitor(patience=5)
        with self.assertRaises(TypeError):
            m.should_stop()

    # --- Regression: update() received wrong arguments ---
    def test_update_correct_signature(self):
        """update(epoch, train_loss, val_metric) must not raise."""
        m = EarlyStoppingMonitor(patience=5)
        result = m.update(1, 0.5, 0.4)
        self.assertIsInstance(result, bool)

    def test_update_wrong_arg_count_raises(self):
        """Regression: was called as update(val_loss, epoch) — too few args."""
        m = EarlyStoppingMonitor(patience=5)
        with self.assertRaises(TypeError):
            m.update(0.4, 1)      # 2 positional args, 3 required

    # --- Behavioural tests ---
    def test_no_stop_with_improvement(self):
        m = EarlyStoppingMonitor(patience=5, warmup_epochs=2)
        for epoch, v in enumerate([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], start=1):
            m.update(epoch, v + 0.05, v)
        self.assertFalse(m.should_stop)

    def test_plateau_triggers_stop(self):
        m = EarlyStoppingMonitor(patience=3, warmup_epochs=0)
        m.update(1, 1.0, 1.0)
        m.update(2, 0.9, 0.8)
        # Plateau: no improvement for 3 epochs
        m.update(3, 0.8, 0.8)
        m.update(4, 0.8, 0.8)
        m.update(5, 0.8, 0.8)
        self.assertTrue(m.should_stop)
        self.assertIsNotNone(m.stop_reason)

    def test_nan_loss_triggers_stop(self):
        m = EarlyStoppingMonitor(patience=5, warmup_epochs=5)
        m.update(1, float("nan"), 1.0)
        self.assertTrue(m.should_stop)

    def test_best_epoch_tracked(self):
        m = EarlyStoppingMonitor(patience=10, warmup_epochs=0)
        m.update(1, 1.0, 1.0)
        m.update(2, 0.9, 0.7)   # best so far
        m.update(3, 0.8, 0.75)  # worse than 0.7
        self.assertEqual(m.best_epoch, 2)


# ---------------------------------------------------------------------------
# LearnedPositionalEncoding
# ---------------------------------------------------------------------------

class TestLearnedPositionalEncoding(unittest.TestCase):

    def setUp(self):
        self.pe = LearnedPositionalEncoding(d_model=128, max_len=512)

    def test_output_shape_preserved(self):
        x = torch.randn(4, 30, 128)
        out = self.pe(x)
        self.assertEqual(out.shape, x.shape)

    def test_adds_information(self):
        """Zero input plus positional encoding should produce non-zero output."""
        x = torch.zeros(2, 10, 128)
        out = self.pe(x)
        self.assertFalse(torch.all(out == 0))

    def test_different_positions_differ(self):
        """Different sequence positions should have different encoding values."""
        x = torch.zeros(1, 5, 128)
        out = self.pe(x)
        self.assertFalse(torch.all(out[0, 0] == out[0, 1]),
            "Adjacent positions should have different positional encodings")

    def test_exceeding_max_len_raises(self):
        pe = LearnedPositionalEncoding(d_model=64, max_len=10)
        x = torch.randn(1, 11, 64)
        with self.assertRaises(ValueError):
            pe(x)

    def test_gradient_flow(self):
        x = torch.randn(2, 5, 128, requires_grad=True)
        self.pe(x).sum().backward()
        self.assertIsNotNone(x.grad)


# ---------------------------------------------------------------------------
# InternalCoordinateDecoder
# ---------------------------------------------------------------------------

class TestInternalCoordinateDecoder(unittest.TestCase):

    def setUp(self):
        self.d_model = 512
        self.decoder = InternalCoordinateDecoder(
            d_model=self.d_model, nhead=8, num_decoder_layers=4,
            dim_feedforward=2048, dropout=0.1, max_len=512
        )

    def test_causal_mask_shape_and_values(self):
        seq_len = 10
        mask = self.decoder.generate_causal_mask(seq_len, torch.device("cpu"))
        self.assertEqual(mask.shape, (seq_len, seq_len))
        self.assertEqual(mask.dtype, torch.bool)
        # Diagonal and below: False (attend)
        for i in range(seq_len):
            for j in range(i + 1):
                self.assertFalse(mask[i, j])
        # Above diagonal: True (block)
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                self.assertTrue(mask[i, j])

    def test_forward_pass_shape(self):
        batch, tgt, src = 4, 15, 20
        pred = self.decoder(
            torch.randn(batch, tgt, 3),
            torch.randn(batch, src, self.d_model),
        )
        self.assertEqual(pred["r"].shape, (batch, tgt))

    def test_forward_with_padding_masks(self):
        batch, tgt, src = 4, 10, 15
        # True=padding (correct convention)
        tgt_mask = torch.zeros(batch, tgt, dtype=torch.bool)
        tgt_mask[:, -3:] = True
        src_mask = torch.zeros(batch, src, dtype=torch.bool)
        src_mask[:, -5:] = True
        pred = self.decoder(
            torch.randn(batch, tgt, 3),
            torch.randn(batch, src, self.d_model),
            tgt_key_padding_mask=tgt_mask,
            memory_key_padding_mask=src_mask,
        )
        self.assertEqual(pred["r"].shape, (batch, tgt))

    def test_gradient_flow(self):
        pred = self.decoder(torch.randn(2, 8, 3), torch.randn(2, 12, self.d_model))
        (pred["r"].sum() + pred["theta"].sum() + pred["phi"].sum()).backward()
        has_grad = any(
            p.grad is not None for p in self.decoder.parameters() if p.requires_grad
        )
        self.assertTrue(has_grad)


# ---------------------------------------------------------------------------
# EncoderDecoderTransformer
# ---------------------------------------------------------------------------

class TestEncoderDecoderTransformer(unittest.TestCase):

    def setUp(self):
        self.vocab_size = 500
        self.d_model = 256
        self.model = EncoderDecoderTransformer(
            vocab_size=self.vocab_size, pad_idx=0, bos_idx=2, eos_idx=3,
            d_model=self.d_model, nhead=4,
            num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=512, dropout=0.1, max_len=128
        )

    def test_encoder_output_shape(self):
        batch, src = 4, 20
        out = self.model.encode(torch.randint(0, self.vocab_size, (batch, src)))
        self.assertEqual(out.shape, (batch, src, self.d_model))

    def test_encoder_with_padding_mask(self):
        batch, src = 4, 20
        src_tokens = torch.randint(0, self.vocab_size, (batch, src))
        src_mask = torch.zeros(batch, src, dtype=torch.bool)
        src_mask[:, -5:] = True  # last 5 are padding
        out = self.model.encode(src_tokens, src_mask)
        self.assertEqual(out.shape, (batch, src, self.d_model))

    def test_forward_pass_shape(self):
        batch, src, tgt = 4, 20, 15
        pred = self.model(
            torch.randint(0, self.vocab_size, (batch, src)),
            torch.randn(batch, tgt, 3),
        )
        for k in ("r", "theta", "phi"):
            self.assertEqual(pred[k].shape, (batch, tgt))

    def test_forward_with_both_masks(self):
        batch, src, tgt = 4, 20, 15
        src_mask = torch.zeros(batch, src, dtype=torch.bool); src_mask[:, -5:] = True
        tgt_mask = torch.zeros(batch, tgt, dtype=torch.bool); tgt_mask[:, -3:] = True
        pred = self.model(
            torch.randint(0, self.vocab_size, (batch, src)),
            torch.randn(batch, tgt, 3), src_mask, tgt_mask,
        )
        self.assertEqual(pred["r"].shape, (batch, tgt))

    def test_autoregressive_generation_shape(self):
        batch, src, max_atoms = 2, 20, 25
        coords, vmask = self.model.generate(
            torch.randint(0, self.vocab_size, (batch, src)),
            max_atoms=max_atoms,
        )
        self.assertEqual(coords.shape, (batch, max_atoms, 3))
        self.assertEqual(vmask.shape,  (batch, max_atoms))
        self.assertEqual(vmask.dtype,  torch.bool)

    def test_generation_bos_is_zeros(self):
        coords, _ = self.model.generate(
            torch.randint(0, self.vocab_size, (2, 20)), max_atoms=10
        )
        self.assertTrue(torch.all(coords[:, 0, :] == 0.0))

    def test_generation_output_ranges(self):
        coords, _ = self.model.generate(
            torch.randint(0, self.vocab_size, (4, 20)), max_atoms=15
        )
        r, theta, phi = coords[:, 1:, 0], coords[:, 1:, 1], coords[:, 1:, 2]
        self.assertTrue(torch.all(r >= 0.5) and torch.all(r <= 3.0))
        self.assertTrue(torch.all(theta >= 0.0) and torch.all(theta <= 180.0))
        self.assertTrue(torch.all(phi >= -180.0) and torch.all(phi <= 180.0))

    def test_gradient_flow_end_to_end(self):
        pred = self.model(
            torch.randint(0, self.vocab_size, (2, 15)),
            torch.randn(2, 10, 3),
        )
        (pred["r"].sum() + pred["theta"].sum() + pred["phi"].sum()).backward()
        enc_has_grad = any(
            p.grad is not None for p in self.model.encoder.parameters() if p.requires_grad
        )
        dec_has_grad = any(
            p.grad is not None for p in self.model.decoder.parameters() if p.requires_grad
        )
        self.assertTrue(enc_has_grad, "Encoder should have gradients")
        self.assertTrue(dec_has_grad, "Decoder should have gradients")

    def test_batch_size_consistency(self):
        for bs in (1, 2, 8):
            pred = self.model(
                torch.randint(0, self.vocab_size, (bs, 20)),
                torch.randn(bs, 15, 3),
            )
            self.assertEqual(pred["r"].shape, (bs, 15))

    def test_variable_sequence_lengths(self):
        for src in (10, 20, 50):
            for tgt in (5, 15, 30):
                pred = self.model(
                    torch.randint(0, self.vocab_size, (4, src)),
                    torch.randn(4, tgt, 3),
                )
                self.assertEqual(pred["r"].shape, (4, tgt))

    def test_special_token_indices(self):
        self.assertEqual(self.model.pad_idx, 0)
        self.assertEqual(self.model.bos_idx, 2)
        self.assertEqual(self.model.eos_idx, 3)

    def test_parameter_count(self):
        n = sum(p.numel() for p in self.model.parameters())
        self.assertGreater(n, 100_000)
        self.assertLess(n, 10_000_000)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics(unittest.TestCase):

    def test_accuracy_perfect(self):
        acc = classification_accuracy(torch.eye(5), torch.arange(5))
        self.assertAlmostEqual(acc, 100.0)

    def test_accuracy_zero(self):
        acc = classification_accuracy(torch.eye(5), torch.tensor([1, 2, 3, 4, 0]))
        self.assertAlmostEqual(acc, 0.0)

    def test_accuracy_empty(self):
        acc = classification_accuracy(torch.zeros(0, 3), torch.zeros(0, dtype=torch.long))
        self.assertAlmostEqual(acc, 0.0)

    def test_compute_mae(self):
        mae = compute_mae(torch.tensor([1.0, 2.0, 3.0]),
                          torch.tensor([0.0, 3.0, 2.0]))  # errors: 1,1,1
        self.assertAlmostEqual(mae, 1.0)

    def test_circular_mse_wraparound(self):
        """Angles +179° and -179° are only 2° apart; loss must be small."""
        loss = circular_mse_loss(torch.tensor([179.0]), torch.tensor([-179.0]))
        self.assertLess(loss.item(), 0.01)

    def test_circular_mae_wraparound(self):
        mae = circular_mae_loss(torch.tensor([179.0]), torch.tensor([-179.0]))
        self.assertLess(mae.item(), 0.1)   # ~2° ≈ 0.035 rad

    def test_circular_mse_identical(self):
        loss = circular_mse_loss(torch.tensor([45.0]), torch.tensor([45.0]))
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_focal_loss_scalar(self):
        loss = FocalLoss(gamma=2.0)(torch.randn(8, 5), torch.randint(0, 5, (8,)))
        self.assertEqual(loss.shape, torch.Size([]))

    def test_focal_loss_nonnegative(self):
        loss = FocalLoss(gamma=2.0)(torch.randn(8, 5), torch.randint(0, 5, (8,)))
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_focal_loss_with_class_weights(self):
        weights = torch.ones(5)
        loss = FocalLoss(alpha=weights, gamma=2.0)(
            torch.randn(8, 5), torch.randint(0, 5, (8,))
        )
        self.assertGreaterEqual(loss.item(), 0.0)


# ---------------------------------------------------------------------------
# Internal coordinate generation (requires RDKit)
# ---------------------------------------------------------------------------

class TestGeometricCalculations(unittest.TestCase):

    def setUp(self):
        if not RDKIT_AVAILABLE:
            self.skipTest("RDKit not available")

    def test_distance(self):
        self.assertAlmostEqual(
            calculate_distance(np.array([0., 0., 0.]), np.array([1., 0., 0.])),
            1.0, places=5)
        self.assertAlmostEqual(
            calculate_distance(np.array([0., 0., 0.]), np.array([1., 1., 1.])),
            np.sqrt(3.0), places=5)

    def test_angle_90(self):
        self.assertAlmostEqual(
            calculate_angle(np.array([1.,0.,0.]), np.array([0.,0.,0.]), np.array([0.,1.,0.])),
            90.0, places=1)

    def test_angle_180(self):
        self.assertAlmostEqual(
            calculate_angle(np.array([1.,0.,0.]), np.array([0.,0.,0.]), np.array([-1.,0.,0.])),
            180.0, places=1)

    def test_dihedral_trans(self):
        p1 = np.array([1., 1., 0.])
        p2 = np.array([0., 1., 0.])
        p3 = np.array([0., 0., 0.])
        p4 = np.array([-1., 0., 0.])
        self.assertAlmostEqual(abs(calculate_dihedral(p1, p2, p3, p4)), 180.0, places=0)

    def test_dihedral_cis(self):
        p1 = np.array([1., 1., 0.])
        p2 = np.array([0., 1., 0.])
        p3 = np.array([0., 0., 0.])
        p4 = np.array([1., 0., 0.])
        self.assertAlmostEqual(calculate_dihedral(p1, p2, p3, p4), 0.0, places=0)


class TestInternalCoordsRoundTrip(unittest.TestCase):

    def setUp(self):
        if not RDKIT_AVAILABLE:
            self.skipTest("RDKit not available")

    def _mol_and_coords(self, smiles):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z]
                           for i in range(mol.GetNumAtoms())], dtype=np.float64)
        return mol, coords

    def _round_trip_error(self, smiles):
        mol, coords = self._mol_and_coords(smiles)
        ic, refs = coords_to_internal(coords, mol)
        recon = internal_to_coords(ic, refs)
        d_orig  = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        d_recon = np.linalg.norm(recon[:, None]  - recon[None, :],  axis=-1)
        return np.max(np.abs(d_orig - d_recon))

    def test_ethanol(self):
        self.assertLess(self._round_trip_error("CCO"), 0.001)

    def test_benzene(self):
        self.assertLess(self._round_trip_error("c1ccccc1"), 0.001)

    def test_isobutane(self):
        self.assertLess(self._round_trip_error("CC(C)C"), 0.001)

    def test_acetic_acid(self):
        self.assertLess(self._round_trip_error("CC(=O)O"), 0.001)

    def test_naphthalene(self):
        self.assertLess(self._round_trip_error("c1ccc2ccccc2c1"), 0.001)

    def test_coordinate_ranges(self):
        mol, coords = self._mol_and_coords("CC(=O)Oc1ccccc1")
        ic, _ = coords_to_internal(coords, mol)
        for i in range(1, len(ic)):
            self.assertGreater(ic[i, 0], 0.0)
            self.assertLess(ic[i, 0], 5.0)
        for i in range(2, len(ic)):
            self.assertGreaterEqual(ic[i, 1], 0.0)
            self.assertLessEqual(ic[i, 1], 180.0)
        for i in range(3, len(ic)):
            self.assertGreaterEqual(ic[i, 2], -180.0)
            self.assertLessEqual(ic[i, 2], 180.0)

    def test_reference_atoms_point_backward(self):
        mol, coords = self._mol_and_coords("CC(C)(C)C")
        _, refs = coords_to_internal(coords, mol)
        for i, row in enumerate(refs):
            for j in range(3):
                self.assertLessEqual(refs[i, j], i,
                    f"Atom {i} ref[{j}]={refs[i,j]} must point to an earlier atom")

    def test_atom0_is_origin(self):
        mol, coords = self._mol_and_coords("CCCC")
        ic, _ = coords_to_internal(coords, mol)
        self.assertTrue(np.allclose(ic[0], [0, 0, 0]))


class TestHDF5AtomMapping(unittest.TestCase):

    def setUp(self):
        if not RDKIT_AVAILABLE:
            self.skipTest("RDKit not available")

    def test_mapping_simple_molecule(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        smiles = "CCO"
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol)
        conf = mol.GetConformer()
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z]
                           for i in range(mol.GetNumAtoms())], dtype=np.float64)
        result = map_hdf5_to_rdkit_order(smiles, atoms, coords, verbose=False)
        self.assertIsNotNone(result)
        mapping, _ = result
        self.assertEqual(len(mapping), len(atoms))
        self.assertTrue(np.all(mapping >= 0) and np.all(mapping < len(atoms)))
        self.assertEqual(len(set(mapping)), len(mapping))  # permutation

    def test_invalid_smiles_returns_none(self):
        result = map_hdf5_to_rdkit_order("INVALID_SMILES", ["C"], np.zeros((1, 3)))
        self.assertIsNone(result)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
