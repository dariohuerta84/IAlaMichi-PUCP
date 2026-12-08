"""
OSI-approved open-source training optimization utilities for KallpaCOER v3:
- `ModelEMA` (Exponential Moving Average with warmup ramp, Apache-2.0 pattern from `timm`)
- `DropPath` (Stochastic Depth, Apache-2.0 pattern from `timm`)
- `OfficialSkillLoss` (Direct differentiable Kaggle competition metric loss)
- `CosineWarmupLR` (Linear warmup + cosine decay scheduler)
- `optimize_simplex_weights` (SLSQP out-of-fold per-variable / per-regime ensemble solver, SciPy BSD-3)
- `evaluate_official` (Exact competition 3h & 24h evaluation with 00Z vs 03-21Z breakdown)
"""

from __future__ import annotations

import copy
import math
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from train.kallpacoer_v3.features import OFFICIAL_DEN, VARS


class DropPath(nn.Module):
    """Stochastic Depth per sample (pattern from Ross Wightman's `timm`, Apache-2.0)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * rand.floor()


class ModelEMA:
    """
    Exponential Moving Average of model parameters & buffers (pattern from `timm.utils.ModelEmaV3`,
    Apache-2.0). Uses a warmup ramp so early epochs aren't anchored to random initialization.
    """

    def __init__(self, model: nn.Module, decay: float = 0.992, min_decay: float = 0.0) -> None:
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.min_decay = float(min_decay)
        self.updates = 0

    def _get_decay(self) -> float:
        self.updates += 1
        d = 1.0 - (1.0 + self.updates / 10.0) ** -0.75
        return max(self.min_decay, min(self.decay, d))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self._get_decay()
        ema_params = [p for p in self.module.parameters() if p.dtype.is_floating_point]
        src_params = [p.detach() for p in model.parameters() if p.dtype.is_floating_point]
        if ema_params:
            torch._foreach_lerp_(ema_params, src_params, 1.0 - d)
        for eb, sb in zip(self.module.buffers(), model.buffers()):
            if eb.dtype.is_floating_point:
                eb.lerp_(sb.detach(), 1.0 - d)
            else:
                eb.copy_(sb)


class OfficialSkillLoss(nn.Module):
    """
    Directly optimizes the official Hackathon IA PUCP 2026 competition metric:
        skill = 1 - mean_v( RMSE_v / OFFICIAL_DEN_v )

    Supports optional per-sample temporal/hour weights and optional spatial gradient term.
    """

    def __init__(
        self,
        grad_weight: float = 0.0,
        var_boost: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.register_buffer("den", torch.tensor(OFFICIAL_DEN, dtype=torch.float32))
        self.register_buffer("boost", torch.tensor(var_boost, dtype=torch.float32))
        self.grad_weight = float(grad_weight)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """pred, target: (B, 70, 35, 4); sample_weight: optional (B,)."""
        sq = (pred - target).float().pow(2)
        if sample_weight is not None:
            w = sample_weight.float()[:, None, None, None]
            w = w / w.mean().clamp_min(1e-6)
            mse_v = (sq * w).mean(dim=(0, 1, 2))
        else:
            mse_v = sq.mean(dim=(0, 1, 2))
        rmse_v = torch.sqrt(mse_v + 1e-6)
        loss = (self.boost * (rmse_v / self.den)).sum() / self.boost.sum()

        if self.grad_weight > 0.0:
            dy_p = (pred[:, 1:, :, :] - pred[:, :-1, :, :]).float() / self.den
            dy_t = (target[:, 1:, :, :] - target[:, :-1, :, :]).float() / self.den
            dx_p = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).float() / self.den
            dx_t = (target[:, :, 1:, :] - target[:, :, :-1, :]).float() / self.den
            loss = loss + self.grad_weight * (F.l1_loss(dy_p, dy_t) + F.l1_loss(dx_p, dx_t))
        return loss


def make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.08,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_official(pred: np.ndarray, true: np.ndarray, hours: np.ndarray) -> dict:
    """Compute exact competition skill score and RMSE breakdowns (3h, 24h, 00Z, 03-21Z)."""
    p = pred.astype(np.float64, copy=True)
    p[..., 0] = np.clip(p[..., 0], 0.0, 100.0)
    y = true.astype(np.float64, copy=False)

    m3 = (hours % 3) == 0
    m0 = hours == 0
    mn0 = m3 & (hours != 0)

    def _stats(mask: np.ndarray) -> tuple[float, list[float]]:
        if not np.any(mask):
            return float("nan"), [float("nan")] * 4
        rmse = np.sqrt(np.mean((p[mask] - y[mask]) ** 2, axis=(0, 1, 2)))
        skill = float(1.0 - np.mean(rmse / OFFICIAL_DEN))
        return skill, [float(v) for v in rmse]

    s3, r3 = _stats(m3)
    s24, r24 = _stats(np.ones(len(hours), dtype=bool))
    s0, r0 = _stats(m0)
    sn0, rn0 = _stats(mn0)
    return {
        "skill_3h": s3,
        "rmse_3h": dict(zip(VARS, [round(v, 4) for v in r3])),
        "rmse_3h_arr": r3,
        "skill_24h": s24,
        "rmse_00z": [round(v, 4) for v in r0],
        "skill_00z": s0,
        "rmse_03_21z": [round(v, 4) for v in rn0],
        "skill_03_21z": sn0,
        "n_3h": int(m3.sum()),
    }


def optimize_simplex_weights(
    preds_list: list[np.ndarray],
    target: np.ndarray,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find optimal convex combination weights (sum_m w_{m,v} = 1, w >= 0) per variable v
    minimizing RMSE_v using SciPy SLSQP (BSD-3), with mild uniform L2 shrinkage to prevent
    overfitting ensemble weights.

    Args:
        preds_list: list of M arrays each of shape (N, 70, 35, 4)
        target: (N, 70, 35, 4)
    Returns:
        weights: (M, 4) float64
        blended: (N, 70, 35, 4) float32
    """
    M = len(preds_list)
    weights = np.zeros((M, 4), dtype=np.float64)
    y = target.astype(np.float64)

    for v in range(4):
        # Compute M x M Gram matrix of residuals E_i = pred_i - target for instant exact quadratic solve!
        E = np.stack([(p[..., v].astype(np.float64) - y[..., v]).ravel() for p in preds_list], axis=0)  # (M, K)
        # Scale by 1 / K so objective = MSE(w)
        K = E.shape[1]
        G = (E @ E.T) / float(K)
        u = np.ones(M, dtype=np.float64) / M

        def obj(w: np.ndarray) -> float:
            return float(w @ G @ w + l2_reg * np.sum((w - u) ** 2))

        def jac(w: np.ndarray) -> np.ndarray:
            return 2.0 * (G @ w + l2_reg * (w - u))

        res = minimize(
            obj,
            x0=u,
            jac=jac,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * M,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(M)},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w /= w.sum()
        weights[:, v] = w

    blended = np.zeros_like(preds_list[0], dtype=np.float64)
    for m_idx, p in enumerate(preds_list):
        blended += p.astype(np.float64) * weights[m_idx][None, None, None, :]
    blended[..., 0] = np.clip(blended[..., 0], 0.0, 100.0)
    return weights, blended.astype(np.float32)
