# Shared model definitions for the UOT-attention sensor toy problem.
# Both sensor_grid_search.py and ood_probes.py import from here.

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


AMPLITUDE    = 1.0
LENGTHSCALE  = 0.1
THETA_RANGE  = (3 * LENGTHSCALE, 1.0 - 3 * LENGTHSCALE)
NUM_SENSORS  = 64
NOISE_VALUES = [0.1, 0.5, 1.0]
NOISE_LEVELS = torch.tensor(NOISE_VALUES)


def adjusted_uot_max_iter(base_iter: int, tau1: float, tau2: float) -> int:
    # tau=inf (hard constraint) needs to end on the right Sinkhorn half-step.
    if tau1 == float("inf") and tau2 == float("inf"):
        return 100
    if tau2 == float("inf"):
        return base_iter if base_iter % 2 == 0 else base_iter + 1
    if tau1 == float("inf"):
        return base_iter if base_iter % 2 == 1 else base_iter + 1
    return base_iter


class BiUnbalancedSinkhornDistance(nn.Module):
    """Sinkhorn distance with independent row/column marginal relaxation (tau1, tau2)."""

    def __init__(self, eps, max_iter, tau1, tau2, reduction="none"):
        super().__init__()
        self.eps = eps
        self.max_iter = adjusted_uot_max_iter(max_iter, tau1, tau2)
        self.tau1, self.tau2 = tau1, tau2
        self.gamma1 = 1.0 if tau1 == float("inf") else (tau1 / (tau1 + eps) if tau1 > 0 else 0.0)
        self.gamma2 = 1.0 if tau2 == float("inf") else (tau2 / (tau2 + eps) if tau2 > 0 else 0.0)
        self.reduction = reduction

    def M(self, C, u, v):
        return (-C + u.unsqueeze(-1) + v.unsqueeze(-2)) / self.eps

    def forward(self, c):
        C = -c
        x_points, y_points = C.shape[-2], C.shape[-1]
        batch_size = C.shape[0]

        mu = torch.full((batch_size, x_points), 1.0, device=C.device)
        nu = torch.full((batch_size, y_points), 1.0, device=C.device)
        u, v = torch.zeros_like(mu), torch.zeros_like(nu)

        # Degenerate cases: one or both penalties are zero
        if self.tau1 == 0.0 and self.tau2 == 0.0:
            return torch.exp(self.M(C, u, v)), C, u, v
        if self.tau2 == 0.0:
            log_K_sum = torch.logsumexp(self.M(C, u, v), dim=-1).view_as(mu)
            u = self.gamma1 * self.eps * (torch.log(mu) - log_K_sum)
            return torch.exp(self.M(C, u, v)), C, u, v
        if self.tau1 == 0.0:
            log_K_sum = torch.logsumexp(self.M(C, u, v).transpose(-2, -1), dim=-1).view_as(nu)
            v = self.gamma2 * self.eps * (torch.log(nu) - log_K_sum)
            return torch.exp(self.M(C, u, v)), C, u, v

        thresh = 1e-12
        hard_col_constraint = self.tau2 == float("inf")
        for i in range(self.max_iter):
            if i % 2 == 0:
                u1 = u
                u = self.eps * (torch.log(mu) - torch.logsumexp(self.M(C, u, v), dim=-1).view_as(mu)) + u
                u = self.gamma1 * u
                err = (u - u1).abs().sum(-1).mean()
                if not hard_col_constraint and err.item() < thresh:
                    break
            else:
                v = self.eps * (torch.log(nu) - torch.logsumexp(self.M(C, u, v).transpose(-2, -1), dim=-1).view_as(nu)) + v
                v = self.gamma2 * v

        return torch.exp(self.M(C, u, v)), C, u, v


class OTAttention(nn.Module):
    def __init__(self, d_model, n_heads, UOT_max_iter=5, tau1=float("inf"), tau2=0.0,
                 qk_normalize=True, qk_scale=1.0, qk_norm_eps=1e-6, qk_learnable_scale=True):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.qk_normalize = qk_normalize
        self.qk_norm_eps = qk_norm_eps
        self.qk_learnable_scale = qk_learnable_scale
        # Log-parameterised so scale stays positive; see Henry et al. 2020 (QK-norm).
        init_log_scale = float(np.log(max(qk_scale, 1e-8)))
        if qk_learnable_scale:
            self.log_qk_scale = nn.Parameter(torch.tensor(init_log_scale))
        else:
            self.register_buffer("log_qk_scale", torch.tensor(init_log_scale))
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.sinkhorn = BiUnbalancedSinkhornDistance(
            eps=1.0, max_iter=UOT_max_iter, tau1=tau1, tau2=tau2)

    def current_scale(self) -> float:
        return float(self.log_qk_scale.detach().exp().item())

    def forward(self, x):
        B, T, C = x.shape
        q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        if self.qk_normalize:
            q = F.normalize(q, p=2, dim=-1, eps=self.qk_norm_eps)
            k = F.normalize(k, p=2, dim=-1, eps=self.qk_norm_eps)
            attn_score = self.log_qk_scale.exp() * (q @ k.transpose(-2, -1))
        else:
            attn_score = (q @ k.transpose(-2, -1)) / np.sqrt(self.d_k)

        attn_weights, _, _, _ = self.sinkhorn(attn_score.view(-1, T, T))
        attn_weights = attn_weights.view(B, self.n_heads, T, T)
        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), attn_weights


class OTEncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=128, UOT_max_iter=5, tau1=float("inf"), tau2=0.0,
                 qk_normalize=True, qk_scale=1.0, qk_norm_eps=1e-6, qk_learnable_scale=True):
        super().__init__()
        self.attn = OTAttention(d_model, n_heads, UOT_max_iter, tau1, tau2,
                                qk_normalize=qk_normalize, qk_scale=qk_scale,
                                qk_norm_eps=qk_norm_eps, qk_learnable_scale=qk_learnable_scale)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x):
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class ToyProblemModel(nn.Module):
    def __init__(self, input_dim=3, d_model=32, n_heads=4, n_layers=1,
                 UOT_max_iter=5, tau1=float("inf"), tau2=0.0,
                 qk_normalize=False, qk_scale=1.0, qk_norm_eps=1e-6, qk_learnable_scale=True):
        super().__init__()
        self.feature_proj = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([
            OTEncoderBlock(d_model, n_heads, d_model * 4, UOT_max_iter, tau1, tau2,
                           qk_normalize=qk_normalize, qk_scale=qk_scale,
                           qk_norm_eps=qk_norm_eps, qk_learnable_scale=qk_learnable_scale)
            for _ in range(n_layers)
        ])
        self.regressor = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2),
            nn.GELU(), nn.Linear(d_model // 2, 1), nn.Sigmoid(),
        )

    def qk_scales(self) -> list:
        return [layer.attn.current_scale() for layer in self.layers
                if getattr(layer.attn, "qk_normalize", False)]

    def forward(self, x):
        h = self.feature_proj(x)
        all_attn = []
        for layer in self.layers:
            h, w = layer(h)
            all_attn.append(w)
        return self.regressor(h.mean(dim=1)), all_attn


def data_generator(batch_size=64, num_sensors=NUM_SENSORS,
                   noise_levels=NOISE_LEVELS, amplitude=AMPLITUDE,
                   lengthscale=LENGTHSCALE, theta_range=THETA_RANGE):
    B, N = batch_size, num_sensors
    theta = torch.rand(B) * (theta_range[1] - theta_range[0]) + theta_range[0]
    source_locations = theta.unsqueeze(1)
    sensor_locations = torch.rand(B, N)
    clean_signals = amplitude * torch.exp(
        -0.5 * ((sensor_locations - source_locations) / lengthscale) ** 2
    )
    idx = torch.randint(0, len(noise_levels), (B, N))
    sigma = noise_levels[idx]
    y = clean_signals + sigma * torch.randn(B, N)
    features = torch.stack([sensor_locations, y, sigma], dim=-1)
    return features, source_locations, clean_signals
