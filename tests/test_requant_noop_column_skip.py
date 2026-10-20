"""ReQuant must skip rank-1 G updates on columns with zero accepts (bit-exact)."""

from __future__ import annotations

import unittest

import torch

from auto_quant.kernels.requant import (
    ReQuantConfig,
    requant_from_config,
    requant_from_config_batched,
)


def _bundle(rows=32, cols=64, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    device = torch.device(device)
    W = torch.randn(rows, cols, generator=g, dtype=torch.float32, device=device)
    scale = (torch.rand(rows, cols, generator=g, device=device) * 0.05 + 0.02).to(
        dtype=torch.float32
    )
    zero = torch.zeros_like(scale)
    W_int = torch.clamp(torch.round(W / scale), -8, 7).to(dtype=torch.float32)
    Q = W_int * scale
    X = torch.randn(cols, cols * 2, generator=g, dtype=torch.float32, device=device)
    H = (X @ X.t()) / X.shape[1]
    return W, Q, W_int, scale, zero, H


class TestRequantNoopColumnSkip(unittest.TestCase):
    def test_noop_min_gain_leaves_codes_unchanged_serial_and_batched(self):
        """Huge min_gain_eps ⇒ every column rejects; skip path must not mutate codes."""
        device = torch.device("cpu")
        W, Q, W_int, scale, zero, H = _bundle(device=device)
        cfg = ReQuantConfig(
            num_sweeps=3,
            num_candidates=2,
            min_gain_eps=1e9,
            quiet=True,
            early_stop_consecutive_cols=0,
        )
        Q_s, W_s, n_s = requant_from_config(
            W.clone(),
            Q.clone(),
            W_int.clone(),
            scale.clone(),
            zero.clone(),
            H.clone(),
            None,
            -8,
            7,
            cfg,
        )
        self.assertEqual(n_s, 0)
        self.assertTrue(torch.equal(Q_s, Q))
        self.assertTrue(torch.equal(W_s, W_int))

        B = 3
        Q_b, W_b, n_b = requant_from_config_batched(
            torch.stack([W.clone() for _ in range(B)]),
            torch.stack([Q.clone() for _ in range(B)]),
            torch.stack([W_int.clone() for _ in range(B)]),
            torch.stack([scale.clone() for _ in range(B)]),
            torch.stack([zero.clone() for _ in range(B)]),
            torch.stack([H.clone() for _ in range(B)]),
            None,
            -8,
            7,
            cfg,
        )
        self.assertEqual(int(n_b.sum().item()), 0)
        for b in range(B):
            self.assertTrue(torch.equal(Q_b[b], Q))
            self.assertTrue(torch.equal(W_b[b], W_int))

    def test_serial_batched_parity_with_noop_skip(self):
        """Normal gains: batched kernel must stay bit-exact vs serial after skip fix."""
        device = torch.device("cpu")
        B, rows, cols = 4, 24, 40
        cfg = ReQuantConfig(
            num_sweeps=3,
            num_candidates=2,
            min_gain_eps=0.2,
            quiet=True,
            early_stop_consecutive_cols=0,
        )
        bundles = [
            _bundle(rows=rows, cols=cols, seed=11 + i, device=device) for i in range(B)
        ]
        W = torch.stack([b[0] for b in bundles])
        Q = torch.stack([b[1] for b in bundles])
        W_int = torch.stack([b[2] for b in bundles])
        scale = torch.stack([b[3] for b in bundles])
        zero = torch.stack([b[4] for b in bundles])
        H = torch.stack([b[5] for b in bundles])

        Q_b, W_b, n_b = requant_from_config_batched(
            W.clone(),
            Q.clone(),
            W_int.clone(),
            scale.clone(),
            zero.clone(),
            H.clone(),
            None,
            -8,
            7,
            cfg,
        )
        for b in range(B):
            Qi, Wi, ni = requant_from_config(
                W[b].clone(),
                Q[b].clone(),
                W_int[b].clone(),
                scale[b].clone(),
                zero[b].clone(),
                H[b].clone(),
                None,
                -8,
                7,
                cfg,
            )
            self.assertTrue(torch.equal(Q_b[b], Qi), msg=f"Q mismatch b={b}")
            self.assertTrue(torch.equal(W_b[b], Wi), msg=f"W_int mismatch b={b}")
            self.assertEqual(int(n_b[b].item()), int(ni))


if __name__ == "__main__":
    unittest.main()
