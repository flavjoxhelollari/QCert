"""Differentiable state-vector simulator and hybrid QML model.

Conventions match Qiskit exactly (verified in experiment E0):
  * qubit i is bit i of the basis-state index (little-endian);
  * RY(t) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]];
  * RZ(l) = diag(exp(-i l/2), exp(+i l/2));
  * one layer = RY then RZ on every qubit, then a CNOT ring
    CX(0,1), CX(1,2), ..., CX(q-2,q-1) and, for q > 2, CX(q-1,0).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _bit(idx: torch.Tensor, i: int) -> torch.Tensor:
    return (idx >> i) & 1


def cnot_ring_permutation(q: int) -> torch.Tensor:
    """Index permutation p with new_state = old_state[:, p] for one CNOT ring."""
    n = 2 ** q
    idx = torch.arange(n)
    pairs = [(i, i + 1) for i in range(q - 1)]
    if q > 2:
        pairs.append((q - 1, 0))
    perm = torch.arange(n)
    for c, t in pairs:
        p = idx ^ (_bit(idx, c) << t)      # CX is an involution
        perm = perm[p]                     # compose: apply earlier gates first
    return perm


def z_sign_matrix(q: int) -> torch.Tensor:
    """S[k, i] = +1 if bit i of k is 0 else -1, so z = probs @ S."""
    idx = torch.arange(2 ** q)
    return torch.stack([1 - 2 * _bit(idx, i) for i in range(q)], dim=1).float()


def product_ry_state(angles: torch.Tensor) -> torch.Tensor:
    """Real amplitudes of (x)_i RY(angles[:, i])|0>, shape (B, 2**q)."""
    b, q = angles.shape
    c, s = torch.cos(angles / 2), torch.sin(angles / 2)
    amp = torch.ones(b, 1, dtype=angles.dtype, device=angles.device)
    for i in range(q):
        amp = torch.cat([c[:, i:i + 1] * amp, s[:, i:i + 1] * amp], dim=1)
    return amp


def _apply_1q(state: torch.Tensor, u: torch.Tensor, i: int, q: int) -> torch.Tensor:
    b = state.shape[0]
    v = state.reshape(b, 2 ** (q - i - 1), 2, 2 ** i)
    v = torch.einsum("ab,xhbl->xhal", u, v)
    return v.reshape(b, 2 ** q)


def ry_rz(theta_y: torch.Tensor, theta_z: torch.Tensor) -> torch.Tensor:
    """Matrix of RZ(theta_z) @ RY(theta_y) (RY applied first)."""
    cdt = torch.complex128 if theta_y.dtype == torch.float64 else torch.complex64
    c, s = torch.cos(theta_y / 2), torch.sin(theta_y / 2)
    ry = torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(cdt)
    ph = torch.exp(-0.5j * theta_z.to(cdt))
    rz = torch.stack([torch.stack([ph, torch.zeros_like(ph)]),
                      torch.stack([torch.zeros_like(ph), ph.conj()])])
    return rz @ ry


class HybridQML(nn.Module):
    """x -> tanh(W_phi x + b_phi) -> alpha * s -> RY encoding -> L HEA layers
    -> per-qubit <Z> -> W z + b."""

    def __init__(self, d_in: int, q: int, n_layers: int, n_classes: int, alpha: float = 1.0):
        super().__init__()
        self.d_in, self.q, self.n_layers, self.n_classes = d_in, q, n_layers, n_classes
        self.alpha = float(alpha)
        self.front = nn.Linear(d_in, q)
        self.theta = nn.Parameter(torch.randn(n_layers, q, 2))
        self.head = nn.Linear(q, n_classes)
        self.register_buffer("perm", cnot_ring_permutation(q), persistent=False)
        self.register_buffer("zsign", z_sign_matrix(q), persistent=False)

    # ---- pipeline stages -------------------------------------------------
    def encoder_angles(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * torch.tanh(self.front(x))

    def probs(self, x: torch.Tensor) -> torch.Tensor:
        """Noiseless computational-basis probabilities, shape (B, 2**q)."""
        ang = self.encoder_angles(x)
        cdt = torch.complex128 if ang.dtype == torch.float64 else torch.complex64
        state = product_ry_state(ang).to(cdt)
        for layer in range(self.n_layers):
            for i in range(self.q):
                u = ry_rz(self.theta[layer, i, 0], self.theta[layer, i, 1])
                state = _apply_1q(state, u, i, self.q)
            state = state[:, self.perm]
        return state.real ** 2 + state.imag ** 2

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Noiseless per-qubit Z expectations z_sim(x), shape (B, q)."""
        p = self.probs(x)
        return p @ self.zsign.to(p.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def logits_from_features(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def circuit_weights(self) -> torch.Tensor:
        """Flattened circuit parameters in Qiskit binding order (layer, qubit, [y, z])."""
        return self.theta.detach().reshape(-1)

    def config(self) -> dict:
        return dict(d_in=self.d_in, q=self.q, n_layers=self.n_layers,
                    n_classes=self.n_classes, alpha=self.alpha)


def build_model(cfg: dict) -> HybridQML:
    return HybridQML(cfg["d_in"], cfg["q"], cfg["n_layers"], cfg["n_classes"], cfg["alpha"])
