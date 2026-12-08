#!/usr/bin/env python3
"""
KallpaCOER AutoResearch · Colab Pro GPU (A100 / L4 / T4) Training & Stacking Engine
Hackathon IA PUCP 2026 (DSC PUCP x Grupo IA-PUCP)

Combines:
1. Karpathy `autoresearch` (MIT) fixed-budget hypothesis loop with strict KEEP/DISCARD logging
   to `results.tsv` on dry-season chronological folds (`jun_01_15`, `jun_16_30`).
2. Seven genuinely diverse model families (100% OSI-approved open source, zero external datasets):
   - `unet_split`:      3-scale ResUNet + SE + FiLM + Split Thermo (RH,T) / Wind (U,V) heads
   - `convnextv2_unet`: ConvNeXt-v2 (7x7 depthwise + Global Response Norm GRN + LayerScale + FiLM)
   - `tfno_hybrid`:     Tucker-Factorized 2D Fourier Neural Operator + Local Conv + FiLM
   - `cross_attn_unet`: WRF-to-GFS Spatial Cross-Attention + Bottleneck Multi-Head Self-Attention
   - `dilated_context`: Full-resolution 70x35 Dilated Residual Pyramid (d=1,2,4,8)
   - `bigru_st_unet`:   Temporal BiGRU over GFS time trajectory + Spatial ResUNet (phase-lag modeling)
   - Non-neural orthogonal families:
       * `xgb_gpu`         (GPU XGBoost hist per-pixel residual trees, Apache-2.0)
       * `physics_ridge`   (Vectorized float64 per-hour per-pixel Ridge with recency decay)
       * `spec00_ridge`    (Dedicated 00 UTC daily WRF spin-up specialist Ridge)
       * `subgrid_analogs` (Upgraded fold-strict historical subgrid wind/RH analogue refiner)
3. Strictly leak-free Leave-One-Fold-Out (LOFO) regime-aware SLSQP convex stacking
   (separate weights for 00 UTC vs 03-21 UTC per variable).
4. Full-train refit (Feb 18 - Jun 30) -> verified `submission_colab_pro.csv` (646,800 rows)
   + portable <100 MB FP16 bundle `modelo_colab_pro.pt` compatible with KallpaCOER 3D.

Usage:
  python autoresearch_colab.py --data-dir /content/data --out-dir /content/outputs --stage all
  python autoresearch_colab.py --data-dir data --out-dir /tmp/test_ar --dry-run
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize

try:
    import xgboost as xgb

    HAS_XGB = True
except Exception:
    HAS_XGB = False

OFFICIAL_DEN = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)
VARS = ("RH", "T", "U", "V")

CHRONO_FOLDS = (
    ("may_late", "2024051600", "2024053100"),
    ("jun_01_15", "2024060100", "2024061600"),
    ("jun_16_30", "2024061600", "2024070100"),
)

R2_BENCHMARK = {
    "jun_01_15": 0.470613,
    "jun_16_30": 0.482236,
}


# =============================================================================
# 1. GPU Precision Detection & Reproducibility
# =============================================================================

def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Auto-select optimal Tensor Core precision: bf16 on Ampere/Ada/Hopper, fp16+GradScaler on T4."""
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return True, torch.bfloat16, False
    return True, torch.float16, True


# =============================================================================
# 2. Stationary Physics & Multi-Scale Topography Feature Engine (Zero Leakage)
# =============================================================================

def times_to_epoch_hours(times_str: np.ndarray) -> np.ndarray:
    iso = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in times_str.astype(str)], dtype="datetime64[h]")
    return iso.astype(np.int64)


def build_sampling_grid(static: dict[str, np.ndarray]) -> np.ndarray:
    glat = static["gfs_lats"].astype(np.float64)
    glon = static["gfs_lons"].astype(np.float64)
    wlat = static["wrf_lats"].astype(np.float64)
    wlon = static["wrf_lons"].astype(np.float64)
    lat, lon = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


def interpolate_gfs_bilinear(X: np.ndarray, static: dict[str, np.ndarray]) -> np.ndarray:
    grid = torch.from_numpy(build_sampling_grid(static))
    raw = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).permute(0, 3, 1, 2)
    out = F.grid_sample(raw, grid.expand(len(X), -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
    return out.permute(0, 2, 3, 1).numpy().astype(np.float32)


def build_static_topography(static: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    dem = static["dem"].astype(np.float32)
    s3 = uniform_filter(dem, size=3, mode="nearest")
    s9 = uniform_filter(dem, size=9, mode="nearest")
    s19 = uniform_filter(dem, size=19, mode="nearest")

    tpi3 = dem - s3
    tpi9 = dem - s9
    tpi19 = dem - s19

    dz_dy, dz_dx = np.gradient(dem / 3000.0)
    slope = np.sqrt(dz_dx**2 + dz_dy**2)
    aspect_norm = np.maximum(slope, 1e-4)
    cos_asp = dz_dx / aspect_norm
    sin_asp = dz_dy / aspect_norm

    d2y = np.gradient(dz_dy, axis=0)
    d2x = np.gradient(dz_dx, axis=1)
    laplacian = d2x + d2y

    sq_mean = uniform_filter(dem * dem, size=5, mode="nearest")
    mean_5 = uniform_filter(dem, size=5, mode="nearest")
    roughness = np.sqrt(np.maximum(sq_mean - mean_5 * mean_5, 0.0))

    wlat = static["wrf_lats"].astype(np.float32)
    wlon = static["wrf_lons"].astype(np.float32)
    lat_2d, lon_2d = np.meshgrid(wlat, wlon, indexing="ij")

    raw_chans = [
        dem, tpi3, tpi9, tpi19,
        dz_dx, dz_dy, slope, cos_asp, sin_asp,
        laplacian, roughness, lat_2d, lon_2d,
    ]
    normed = [((c - float(c.mean())) / max(float(c.std()), 1e-5)).astype(np.float32) for c in raw_chans]

    return {
        "features": np.stack(normed, axis=0),  # (13, 70, 35)
        "dem_anom9": tpi9.astype(np.float32),
        "dz_dx": dz_dx.astype(np.float32),
        "dz_dy": dz_dy.astype(np.float32),
        "lat_rad": np.deg2rad(lat_2d).astype(np.float32),
        "lon_deg": lon_2d.astype(np.float32),
    }


def compute_solar_features(hours_utc: np.ndarray, topo: dict[str, np.ndarray]) -> np.ndarray:
    lat_rad = topo["lat_rad"]
    lon_deg = topo["lon_deg"]
    dz_dx = topo["dz_dx"]
    dz_dy = topo["dz_dy"]

    local_solar_h = (hours_utc[:, None, None].astype(np.float32) + lon_deg[None] / 15.0) % 24.0
    ha = (local_solar_h - 12.0) * (np.pi / 12.0)

    cos_sza = np.cos(lat_rad[None]) * np.cos(ha)
    sin_sza_ew = -np.sin(ha)
    sin_sza_ns = -np.sin(lat_rad[None]) * np.cos(ha)

    denom = np.sqrt(1.0 + dz_dx**2 + dz_dy**2)[None]
    raw_proj = (cos_sza - sin_sza_ew * dz_dx[None] - sin_sza_ns * dz_dy[None]) / denom
    daylight = (cos_sza > 0.0).astype(np.float32)
    return np.stack(
        [np.maximum(cos_sza, 0.0), sin_sza_ew * daylight, np.maximum(raw_proj, 0.0) * daylight],
        axis=1,
    ).astype(np.float32)


def lookup_lag_indices(times_str: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    ts_hours = times_to_epoch_hours(times_str)
    pos = {int(h): i for i, h in enumerate(ts_hours)}
    N = len(ts_hours)
    out = np.empty((N, len(lags)), dtype=np.int64)
    for i, h0 in enumerate(ts_hours):
        for j, lag in enumerate(lags):
            target = int(h0 + lag)
            idx = pos.get(target)
            if idx is None:
                step = -1 if lag > 0 else 1
                cur = target
                while cur != h0:
                    cur += step
                    idx = pos.get(cur)
                    if idx is not None:
                        break
                if idx is None:
                    idx = i
            out[i, j] = idx
    return out


LAG_MAP = {
    "causal3": (-2, -1, 0),
    "causal5": (-6, -3, -2, -1, 0),
    "bidir5": (-2, -1, 0, 1, 2),
    "bidir7": (-3, -2, -1, 0, 1, 2, 3),
}


def build_feature_bundle(
    X: np.ndarray,
    times_str: np.ndarray,
    static: dict[str, np.ndarray],
    window_mode: str = "bidir5",
    use_diurnal_ctx: bool = False,
) -> dict[str, Any]:
    """
    Build strictly stationary physical features (zero multi-day date fingerprinting!).
    Works identically on `train.npz`, `test.npz`, and live Open-Meteo GFS forecasts.
    """
    if window_mode not in LAG_MAP:
        raise ValueError(f"Unknown window_mode: {window_mode}")
    lags = LAG_MAP[window_mode]
    is_bidir = max(lags) > 0

    X = np.ascontiguousarray(X, dtype=np.float32)
    times_str = np.asarray(times_str).astype(str)
    N = len(X)
    hours = np.array([int(s[-2:]) for s in times_str], dtype=np.int64)

    topo = build_static_topography(static)
    grid = build_sampling_grid(static)
    xg = interpolate_gfs_bilinear(X, static)  # (N, 70, 35, 4)
    lag_idx = lookup_lag_indices(times_str, lags)

    # 1. COARSE (17x13): lags + instantaneous synoptic dynamics (+ optional stationary ±6h diurnal swing)
    X_lags = X[lag_idx].transpose(0, 1, 4, 2, 3).reshape(N, len(lags) * 4, 17, 13)
    X_cur = X.transpose(0, 3, 1, 2)
    rh_c, t_c, u_c, v_c = X_cur[:, 0], X_cur[:, 1], X_cur[:, 2], X_cur[:, 3]
    du_dy, du_dx = np.gradient(u_c, axis=(1, 2))
    dv_dy, dv_dx = np.gradient(v_c, axis=(1, 2))
    dt_dy, dt_dx = np.gradient(t_c, axis=(1, 2))
    drh_dy, drh_dx = np.gradient(rh_c, axis=(1, 2))
    div_c = du_dx - dv_dy
    vort_c = dv_dx + du_dy
    spd_c = np.sqrt(u_c**2 + v_c**2)
    tc_c = t_c - 273.15
    vp_c = np.clip(rh_c, 0.0, 100.0) * 0.01 * 6.112 * np.exp(17.67 * tc_c / (tc_c + 243.5))
    dyn_list = [div_c, vort_c, dt_dx, -dt_dy, drh_dx, -drh_dy, spd_c, vp_c]

    if use_diurnal_ctx:
        d_lags = (-6, -3, 0, 3, 6) if is_bidir else (-12, -9, -6, -3, 0)
        d_idx = lookup_lag_indices(times_str, d_lags)
        t_win = X[d_idx, :, :, 1]   # (N, 5, 17, 13)
        rh_win = X[d_idx, :, :, 0]
        t_amp = t_win.max(axis=1) - t_win.min(axis=1)
        rh_amp = rh_win.max(axis=1) - rh_win.min(axis=1)
        t_anom_d = t_c - t_win.mean(axis=1)
        rh_anom_d = rh_c - rh_win.mean(axis=1)
        dyn_list.extend([t_amp, rh_amp, t_anom_d, rh_anom_d])

    dyn_c = np.stack(dyn_list, axis=1)
    coarse = np.concatenate([X_lags, dyn_c], axis=1).astype(np.float32)
    del X_lags, dyn_c

    # 2. FINE (70x35): interpolated GFS + temporal tendencies + thermodynamics + orographic forcing + solar
    idx_m1 = lag_idx[:, lags.index(-1)]
    xg_c = xg.transpose(0, 3, 1, 2)  # (N, 4, 70, 35)
    c_fine = 4 + 4 + (4 if is_bidir else 0) + 10 + 3
    fine = np.empty((N, c_fine, 70, 35), dtype=np.float32)
    k = 0
    fine[:, k : k + 4] = xg_c
    k += 4
    fine[:, k : k + 4] = xg_c - xg[idx_m1].transpose(0, 3, 1, 2)
    k += 4
    if is_bidir:
        idx_p1 = lag_idx[:, lags.index(1)]
        fine[:, k : k + 4] = xg[idx_p1].transpose(0, 3, 1, 2) - xg_c
        k += 4

    rh_f = np.clip(xg_c[:, 0], 1.0, 100.0)
    t_f, u_f, v_f = xg_c[:, 1], xg_c[:, 2], xg_c[:, 3]
    tc_f = t_f - 273.15
    es_f = 6.112 * np.exp(17.67 * tc_f / (tc_f + 243.5))
    e_f = (rh_f * 0.01) * es_f
    vpd_f = np.maximum(es_f - e_f, 0.0)
    gamma_td = np.log(np.maximum(e_f / 6.112, 1e-4))
    td_c = (243.5 * gamma_td) / np.maximum(17.67 - gamma_td, 1.0)
    dew_dep = np.clip(tc_f - td_c, 0.0, 45.0)

    dem_anom9 = topo["dem_anom9"][None]
    t_lapse = t_f - 0.0065 * dem_anom9
    tc_l = t_lapse - 273.15
    es_l = 6.112 * np.exp(17.67 * tc_l / (tc_l + 243.5))
    rh_lapse = np.clip(100.0 * e_f / np.maximum(es_l, 0.2), 0.0, 100.0)

    spd_f = np.sqrt(u_f**2 + v_f**2)
    dz_dx = topo["dz_dx"][None]
    dz_dy = topo["dz_dy"][None]
    oro_lift = u_f * dz_dx + v_f * dz_dy
    oro_cross = -u_f * dz_dy + v_f * dz_dx
    anom_km = dem_anom9 / 1000.0
    rh_x_anom = rh_f * anom_km
    t_x_anom = tc_f * anom_km

    fine[:, k + 0] = e_f
    fine[:, k + 1] = vpd_f
    fine[:, k + 2] = dew_dep
    fine[:, k + 3] = t_lapse
    fine[:, k + 4] = rh_lapse
    fine[:, k + 5] = spd_f
    fine[:, k + 6] = oro_lift
    fine[:, k + 7] = oro_cross
    fine[:, k + 8] = rh_x_anom
    fine[:, k + 9] = t_x_anom
    k += 10
    fine[:, k : k + 3] = compute_solar_features(hours, topo)

    # 3. COMPACT STATIONARY SYNOPTIC VECTOR (8 dims)
    syn_cur = xg.mean(axis=(1, 2))
    syn_we = X[:, :, -3:, :].mean(axis=(1, 2)) - X[:, :, :3, :].mean(axis=(1, 2))
    synoptic = np.concatenate([syn_cur, syn_we], axis=1).astype(np.float32)

    return {
        "coarse": coarse,
        "fine": fine,
        "synoptic": synoptic,
        "xg": xg,
        "X_raw": X,
        "hours": hours,
        "static_feats": topo["features"],
        "grid": grid,
        "n_lags": len(lags),
        "window_mode": window_mode,
        "use_diurnal_ctx": use_diurnal_ctx,
    }


class FeatureNormalizer:
    """Fold-strict standardization + recency-weighted physical anchor stats (zero val leakage)."""

    def __init__(self) -> None:
        self.c_mu: np.ndarray | None = None
        self.c_sd: np.ndarray | None = None
        self.f_mu: np.ndarray | None = None
        self.f_sd: np.ndarray | None = None
        self.s_mu: np.ndarray | None = None
        self.s_sd: np.ndarray | None = None
        self.clim: np.ndarray | None = None
        self.gfs_bias: np.ndarray | None = None
        self.resid_sd: np.ndarray | None = None

    def fit(
        self,
        bundle: dict[str, Any],
        Y: np.ndarray,
        times_str: np.ndarray,
        anchor_halflife_days: float = 60.0,
    ) -> "FeatureNormalizer":
        c_tr = bundle["coarse"]
        f_tr = bundle["fine"]
        s_tr = bundle["synoptic"]
        xg_tr = bundle["xg"]
        h_tr = bundle["hours"]

        self.c_mu = c_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        self.c_sd = np.maximum(c_tr.std(axis=(0, 2, 3), keepdims=True), 1e-3).astype(np.float32)
        self.f_mu = f_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
        self.f_sd = np.maximum(f_tr.std(axis=(0, 2, 3), keepdims=True), 1e-3).astype(np.float32)
        self.s_mu = s_tr.mean(axis=0, keepdims=True).astype(np.float32)
        self.s_sd = np.maximum(s_tr.std(axis=0, keepdims=True), 1e-3).astype(np.float32)

        if anchor_halflife_days > 0.0:
            ep_h = times_to_epoch_hours(times_str)
            age_d = (ep_h.max() - ep_h).astype(np.float64) / 24.0
            wt = (2.0 ** (-age_d / anchor_halflife_days)).astype(np.float64)
        else:
            wt = np.ones(len(Y), dtype=np.float64)

        clim = np.zeros((24, 70, 35, 4), dtype=np.float32)
        gfs_bias = np.zeros((24, 70, 35, 4), dtype=np.float32)
        for h in range(24):
            m = h_tr == h
            if not np.any(m):
                continue
            wh = wt[m]
            wh = (wh / wh.sum())[:, None, None, None]
            clim[h] = (Y[m].astype(np.float64) * wh).sum(axis=0).astype(np.float32)
            gfs_bias[h] = ((Y[m] - xg_tr[m]).astype(np.float64) * wh).sum(axis=0).astype(np.float32)
        self.clim = clim
        self.gfs_bias = gfs_bias

        resid = Y - (xg_tr + gfs_bias[h_tr])
        self.resid_sd = np.maximum(resid.std(axis=(0, 1, 2)), 1e-3).astype(np.float32)
        return self

    def transform(self, bundle: dict[str, Any], half_inputs: bool = True) -> dict[str, np.ndarray]:
        in_dtype = np.float16 if half_inputs else np.float32
        c = np.clip((bundle["coarse"] - self.c_mu) / self.c_sd, -8.0, 8.0).astype(in_dtype)
        f = np.clip((bundle["fine"] - self.f_mu) / self.f_sd, -8.0, 8.0).astype(in_dtype)
        s = np.clip((bundle["synoptic"] - self.s_mu) / self.s_sd, -8.0, 8.0).astype(np.float32)
        xg = bundle["xg"].astype(np.float32)
        h = bundle["hours"].astype(np.int64)
        anchor_gfs = (xg + self.gfs_bias[h]).astype(np.float32)
        clim_h = self.clim[h].astype(np.float32)
        return {
            "coarse": c,
            "fine": f,
            "synoptic": s,
            "xg": xg,
            "anchor_gfs": anchor_gfs,
            "clim_h": clim_h,
            "hours": h,
        }

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "c_mu": self.c_mu, "c_sd": self.c_sd,
            "f_mu": self.f_mu, "f_sd": self.f_sd,
            "s_mu": self.s_mu, "s_sd": self.s_sd,
            "clim": self.clim, "gfs_bias": self.gfs_bias,
            "resid_sd": self.resid_sd,
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, np.ndarray]) -> "FeatureNormalizer":
        obj = cls()
        for k, v in d.items():
            setattr(obj, k, np.asarray(v, dtype=np.float32))
        return obj


# =============================================================================
# 3. Optimization Utilities (EMA, DropPath, OfficialSkillLoss, Cosine, SLSQP)
# =============================================================================

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.990) -> None:
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    def _get_decay(self) -> float:
        self.updates += 1
        d = 1.0 - (1.0 + self.updates / 10.0) ** -0.75
        return min(self.decay, d)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self._get_decay()
        ema_p = [p for p in self.module.parameters() if p.dtype.is_floating_point]
        src_p = [p.detach() for p in model.parameters() if p.dtype.is_floating_point]
        if ema_p:
            torch._foreach_lerp_(ema_p, src_p, 1.0 - d)
        for eb, sb in zip(self.module.buffers(), model.buffers()):
            if eb.dtype.is_floating_point:
                eb.lerp_(sb.detach(), 1.0 - d)
            else:
                eb.copy_(sb)


class OfficialSkillLoss(nn.Module):
    def __init__(self, grad_weight: float = 0.0, var_boost: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)) -> None:
        super().__init__()
        self.register_buffer("den", torch.tensor(OFFICIAL_DEN, dtype=torch.float32))
        self.register_buffer("boost", torch.tensor(var_boost, dtype=torch.float32))
        self.grad_weight = float(grad_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, sample_weight: torch.Tensor | None = None) -> torch.Tensor:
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
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_official(pred: np.ndarray, true: np.ndarray, hours: np.ndarray) -> dict[str, Any]:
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
        return float(1.0 - np.mean(rmse / OFFICIAL_DEN)), [float(v) for v in rmse]

    s3, r3 = _stats(m3)
    s24, _ = _stats(np.ones(len(hours), dtype=bool))
    s0, r0 = _stats(m0)
    sn0, rn0 = _stats(mn0)
    return {
        "skill_3h": s3,
        "rmse_3h": dict(zip(VARS, [round(v, 4) for v in r3])),
        "rmse_3h_arr": r3,
        "skill_24h": s24,
        "skill_00z": s0,
        "rmse_00z": [round(v, 4) for v in r0],
        "skill_03_21z": sn0,
        "rmse_03_21z": [round(v, 4) for v in rn0],
        "n_3h": int(m3.sum()),
    }


def optimize_simplex_weights(
    preds_list: list[np.ndarray],
    target: np.ndarray,
    l2_reg: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    M = len(preds_list)
    weights = np.zeros((M, 4), dtype=np.float64)
    y = target.astype(np.float64)
    for v in range(4):
        E = np.stack([(p[..., v].astype(np.float64) - y[..., v]).ravel() for p in preds_list], axis=0)
        G = (E @ E.T) / float(E.shape[1])
        u = np.ones(M, dtype=np.float64) / M
        res = minimize(
            lambda w: float(w @ G @ w + l2_reg * np.sum((w - u) ** 2)),
            x0=u,
            jac=lambda w: 2.0 * (G @ w + l2_reg * (w - u)),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * M,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(M)},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w /= w.sum()
        weights[:, v] = w

    blended = np.zeros_like(preds_list[0], dtype=np.float64)
    for mi, p in enumerate(preds_list):
        blended += p.astype(np.float64) * weights[mi][None, None, None, :]
    blended[..., 0] = np.clip(blended[..., 0], 0.0, 100.0)
    return weights, blended.astype(np.float32)


# =============================================================================
# 4. Six Diverse Neural Architectures (with Optional Split Thermo/Wind Heads)
# =============================================================================

class ConditionEncoder(nn.Module):
    def __init__(self, syn_dim: int, cond_dim: int = 48) -> None:
        super().__init__()
        self.hour_emb = nn.Embedding(24, 16)
        self.mlp = nn.Sequential(
            nn.Linear(16 + 6 + syn_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

    def forward(self, hour_idx: torch.Tensor, synoptic: torch.Tensor) -> torch.Tensor:
        hf = hour_idx.float()
        ang = 2.0 * math.pi * hf / 24.0
        tfeats = torch.stack(
            [torch.sin(ang), torch.cos(ang), torch.sin(2.0 * ang), torch.cos(2.0 * ang), (hour_idx == 0).float(), hf / 24.0],
            dim=-1,
        )
        return self.mlp(torch.cat([self.hour_emb(hour_idx), tfeats, synoptic], dim=-1))


class SEBlock(nn.Module):
    def __init__(self, ch: int, ratio: int = 4) -> None:
        super().__init__()
        mid = max(8, ch // ratio)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1), nn.SiLU(), nn.Conv2d(mid, ch, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class GRN2d(nn.Module):
    """Global Response Normalization from ConvNeXt-V2 (Apache-2.0)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x.float(), p=2, dim=(2, 3), keepdim=True)
        nx = (gx / (gx.mean(dim=1, keepdim=True) + 1e-6)).to(x.dtype)
        return self.gamma * (x * nx) + self.beta + x


class ResFiLMSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dilation: int = 1, drop_path: float = 0.0, spatial_drop: float = 0.0) -> None:
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.sdrop = nn.Dropout2d(spatial_drop) if spatial_drop > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.se = SEBlock(out_ch)
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = self.sdrop(h * (1.0 + g[:, :, None, None]) + b[:, :, None, None])
        h = self.se(self.gn2(self.conv2(h)))
        return F.silu(self.skip(x) + self.dp(h))


class ConvNeXtV2FiLMBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int, kernel_size: int = 7, expand: int = 3, drop_path: float = 0.0, spatial_drop: float = 0.0) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size, padding=kernel_size // 2, groups=ch)
        self.norm = nn.GroupNorm(1, ch)
        self.pw1 = nn.Conv2d(ch, ch * expand, 1)
        self.grn = GRN2d(ch * expand)
        self.sdrop = nn.Dropout2d(spatial_drop) if spatial_drop > 0.0 else nn.Identity()
        self.pw2 = nn.Conv2d(ch * expand, ch, 1)
        self.film = nn.Linear(cond_dim, ch * 2)
        self.gamma_ls = nn.Parameter(torch.full((1, ch, 1, 1), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        h = self.pw2(self.sdrop(self.grn(F.gelu(self.pw1(h)))))
        return x + self.dp(self.gamma_ls * h)


class SplitOrSharedHead(nn.Module):
    """Decouples smooth thermo-hygrometric (RH, T) prediction from turbulent vector wind (U, V)."""

    def __init__(self, width: int, cond_dim: int, split_heads: bool = True) -> None:
        super().__init__()
        self.split_heads = split_heads
        if split_heads:
            hw = max(24, width // 2)
            self.thermo = nn.Sequential(nn.Conv2d(width, hw, 3, padding=1), nn.GroupNorm(4, hw), nn.SiLU())
            self.wind = nn.Sequential(nn.Conv2d(width, hw, 3, padding=1), nn.GroupNorm(4, hw), nn.SiLU())
            self.thermo_film = nn.Linear(cond_dim, hw * 2)
            self.wind_film = nn.Linear(cond_dim, hw * 2)
            self.out_thermo = nn.Conv2d(hw, 2, 1)
            self.out_wind = nn.Conv2d(hw, 2, 1)
            nn.init.zeros_(self.out_thermo.weight)
            nn.init.zeros_(self.out_thermo.bias)
            nn.init.zeros_(self.out_wind.weight)
            nn.init.zeros_(self.out_wind.bias)
        else:
            self.out_shared = nn.Conv2d(width, 4, 1)
            nn.init.zeros_(self.out_shared.weight)
            nn.init.zeros_(self.out_shared.bias)

    def forward(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if not self.split_heads:
            return self.out_shared(u).permute(0, 2, 3, 1)
        gt, bt = self.thermo_film(cond).chunk(2, dim=-1)
        ht = self.thermo(u)
        ht = ht * (1.0 + gt[:, :, None, None]) + bt[:, :, None, None]
        gw, bw = self.wind_film(cond).chunk(2, dim=-1)
        hw = self.wind(u)
        hw = hw * (1.0 + gw[:, :, None, None]) + bw[:, :, None, None]
        out = torch.cat([self.out_thermo(ht), self.out_wind(hw)], dim=1)
        return out.permute(0, 2, 3, 1)


class BaseDownscaler(nn.Module):
    def __init__(self, grid_np: np.ndarray, static_np: np.ndarray, syn_dim: int, cond_dim: int = 48, static_lat_ch: int = 6) -> None:
        super().__init__()
        self.register_buffer("grid", torch.tensor(grid_np, dtype=torch.float32))
        self.register_buffer("static_feats", torch.tensor(static_np[None], dtype=torch.float32))
        self.static_lat = nn.Parameter(torch.zeros(1, static_lat_ch, 70, 35))
        self.cond_enc = ConditionEncoder(syn_dim=syn_dim, cond_dim=cond_dim)
        self.hour_clim_gate = nn.Parameter(torch.full((24, 4), -2.0))

    def apply_anchor(self, delta_norm: torch.Tensor, anchor_gfs: torch.Tensor, clim_h: torch.Tensor, resid_sd: torch.Tensor, hour_idx: torch.Tensor) -> torch.Tensor:
        w_clim = torch.sigmoid(self.hour_clim_gate[hour_idx])[:, None, None, :]
        base = (1.0 - w_clim) * anchor_gfs + w_clim * clim_h
        return base + delta_norm * resid_sd[None, None, None, :]

    def _hour_map(self, hour_idx: torch.Tensor, H: int, W: int) -> torch.Tensor:
        hf = hour_idx.float()
        ang = 2.0 * math.pi * hf / 24.0
        return torch.stack([torch.sin(ang), torch.cos(ang), (hour_idx == 0).float()], dim=1)[:, :, None, None].expand(-1, -1, H, W)


class AndesUNetFiLMv4(BaseDownscaler):
    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 width: int = 56, drop_path: float = 0.10, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        self.c_in = nn.Conv2d(coarse_ch + 3, width, 3, padding=1)
        self.c_b1 = ResFiLMSEBlock(width, width, cond_dim, dilation=1, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)
        self.c_b2 = ResFiLMSEBlock(width, width, cond_dim, dilation=2, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)

        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        self.e0 = ResFiLMSEBlock(width, width, cond_dim, drop_path=drop_path * 0.3, spatial_drop=spatial_drop * 0.5)
        w1 = int(width * 1.5)
        w1 = (w1 // 8) * 8
        self.down1 = nn.Conv2d(width, w1, 3, stride=2, padding=1)
        self.e1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.6, spatial_drop=spatial_drop)
        w2 = width * 2
        self.down2 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.mid1 = ResFiLMSEBlock(w2, w2, cond_dim, dilation=1, drop_path=drop_path, spatial_drop=spatial_drop)
        self.mid2 = ResFiLMSEBlock(w2, w2, cond_dim, dilation=2, drop_path=drop_path, spatial_drop=spatial_drop)
        self.up1_fuse = nn.Conv2d(w2 + w1, w1, 1)
        self.d1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)
        self.up0_fuse = nn.Conv2d(w1 + width, width, 1)
        self.d0 = ResFiLMSEBlock(width, width, cond_dim, drop_path=0.0, spatial_drop=0.0)
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B = coarse.shape[0]
        cond = self.cond_enc(hour_idx, synoptic)
        hc = F.silu(self.c_in(torch.cat([coarse, self._hour_map(hour_idx, 17, 13)], dim=1)))
        hc = self.c_b2(self.c_b1(hc, cond), cond)
        hc_wrf = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        f0 = F.silu(self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1)))
        s0 = self.e0(f0, cond)
        s1 = self.e1(F.silu(self.down1(s0)), cond)
        m = self.mid2(self.mid1(F.silu(self.down2(s1)), cond), cond)
        u1 = self.d1(F.silu(self.up1_fuse(torch.cat([F.interpolate(m, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))), cond)
        u0 = self.d0(F.silu(self.up0_fuse(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))), cond)
        return self.apply_anchor(self.head(u0, cond), anchor_gfs, clim_h, resid_sd, hour_idx)


class AndesConvNeXtV2UNet(BaseDownscaler):
    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 width: int = 56, drop_path: float = 0.12, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        self.c_in = nn.Conv2d(coarse_ch + 3, width, 3, padding=1)
        self.c_b1 = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=5, expand=2, drop_path=drop_path * 0.5)
        self.c_b2 = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=5, expand=2, drop_path=drop_path * 0.5)
        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        self.e0a = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.3, spatial_drop=spatial_drop * 0.5)
        self.e0b = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)
        w1 = ((int(width * 1.5)) // 8) * 8
        self.down1 = nn.Sequential(nn.GroupNorm(1, width), nn.Conv2d(width, w1, 2, stride=2))
        self.e1a = ConvNeXtV2FiLMBlock(w1, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.7, spatial_drop=spatial_drop)
        self.e1b = ConvNeXtV2FiLMBlock(w1, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.8, spatial_drop=spatial_drop)
        w2 = width * 2
        self.down2 = nn.Sequential(nn.GroupNorm(1, w1), nn.Conv2d(w1, w2, 3, stride=2, padding=1))
        self.mid1 = ConvNeXtV2FiLMBlock(w2, cond_dim, kernel_size=5, expand=3, drop_path=drop_path, spatial_drop=spatial_drop)
        self.mid2 = ConvNeXtV2FiLMBlock(w2, cond_dim, kernel_size=5, expand=3, drop_path=drop_path, spatial_drop=spatial_drop)
        self.up1_fuse = nn.Conv2d(w2 + w1, w1, 1)
        self.d1 = ConvNeXtV2FiLMBlock(w1, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)
        self.up0_fuse = nn.Conv2d(w1 + width, width, 1)
        self.d0a = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=7, expand=3, drop_path=drop_path * 0.2)
        self.d0b = ConvNeXtV2FiLMBlock(width, cond_dim, kernel_size=5, expand=2, drop_path=0.0)
        self.head_norm = nn.GroupNorm(1, width)
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B = coarse.shape[0]
        cond = self.cond_enc(hour_idx, synoptic)
        hc = F.gelu(self.c_in(torch.cat([coarse, self._hour_map(hour_idx, 17, 13)], dim=1)))
        hc = self.c_b2(self.c_b1(hc, cond), cond)
        hc_wrf = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        f0 = self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1))
        s0 = self.e0b(self.e0a(f0, cond), cond)
        s1 = self.e1b(self.e1a(self.down1(F.pad(s0, (0, 1, 0, 0), mode="replicate")), cond), cond)
        m = self.mid2(self.mid1(self.down2(s1), cond), cond)
        u1 = self.d1(self.up1_fuse(torch.cat([F.interpolate(m, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1)), cond)
        u0 = self.d0b(self.d0a(self.up0_fuse(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1)), cond), cond)
        return self.apply_anchor(self.head(F.gelu(self.head_norm(u0)), cond), anchor_gfs, clim_h, resid_sd, hour_idx)


class FactorizedSpectralConv2d(nn.Module):
    def __init__(self, ch: int, modes_h: int = 16, modes_w: int = 10, rank: int = 16) -> None:
        super().__init__()
        self.modes_h, self.modes_w, self.rank = modes_h, modes_w, rank
        self.in_proj = nn.Conv2d(ch, rank, 1)
        self.out_proj = nn.Conv2d(rank, ch, 1)
        scale = 0.25 / math.sqrt(rank)
        self.w1_r = nn.Parameter(scale * torch.randn(rank, rank, modes_h, modes_w))
        self.w1_i = nn.Parameter(scale * torch.randn(rank, rank, modes_h, modes_w))
        self.w2_r = nn.Parameter(scale * torch.randn(rank, rank, modes_h, modes_w))
        self.w2_i = nn.Parameter(scale * torch.randn(rank, rank, modes_h, modes_w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        z = self.in_proj(x).float()
        B, R, H, W = z.shape
        z_ft = torch.fft.rfft2(z, norm="ortho")
        mh, mw = min(self.modes_h, H // 2), min(self.modes_w, W // 2 + 1)
        out_ft = torch.zeros(B, R, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :mh, :mw] = torch.einsum("bixy,ioxy->boxy", z_ft[:, :, :mh, :mw], torch.complex(self.w1_r[:, :, :mh, :mw], self.w1_i[:, :, :mh, :mw]))
        out_ft[:, :, -mh:, :mw] = torch.einsum("bixy,ioxy->boxy", z_ft[:, :, -mh:, :mw], torch.complex(self.w2_r[:, :, :mh, :mw], self.w2_i[:, :, :mh, :mw]))
        out = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho").to(orig_dtype)
        return self.out_proj(out)


class TFNOFiLMBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int, modes_h: int = 14, modes_w: int = 8, rank: int = 16, drop_path: float = 0.0, spatial_drop: float = 0.0) -> None:
        super().__init__()
        self.spec = FactorizedSpectralConv2d(ch, modes_h=modes_h, modes_w=modes_w, rank=rank)
        self.local = nn.Conv2d(ch, ch, 3, padding=1)
        self.gn = nn.GroupNorm(8 if ch % 8 == 0 else 4, ch)
        self.film = nn.Linear(cond_dim, ch * 2)
        self.sdrop = nn.Dropout2d(spatial_drop) if spatial_drop > 0.0 else nn.Identity()
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.gn(self.spec(x) + self.local(x))
        g, b = self.film(cond).chunk(2, dim=-1)
        return x + self.dp(self.sdrop(F.silu(h * (1.0 + g[:, :, None, None]) + b[:, :, None, None])))


class AndesTFNOHybrid(BaseDownscaler):
    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 width: int = 56, depth: int = 4, drop_path: float = 0.10, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        self.c_in = nn.Conv2d(coarse_ch + 3, width, 3, padding=1)
        self.c_fno = TFNOFiLMBlock(width, cond_dim, modes_h=8, modes_w=6, rank=16, drop_path=drop_path * 0.5)
        self.c_res = ResFiLMSEBlock(width, width, cond_dim, drop_path=drop_path * 0.5)
        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        self.stem = ResFiLMSEBlock(width, width, cond_dim)
        self.fno_blocks = nn.ModuleList([
            TFNOFiLMBlock(width, cond_dim, modes_h=16 if i % 2 == 0 else 12, modes_w=10 if i % 2 == 0 else 8, rank=16,
                          drop_path=drop_path * (i + 1) / depth, spatial_drop=spatial_drop)
            for i in range(depth)
        ])
        self.refine = ResFiLMSEBlock(width, width, cond_dim)
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B = coarse.shape[0]
        cond = self.cond_enc(hour_idx, synoptic)
        hc = self.c_res(self.c_fno(F.silu(self.c_in(torch.cat([coarse, self._hour_map(hour_idx, 17, 13)], dim=1))), cond), cond)
        hc_wrf = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        z = self.stem(F.silu(self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1))), cond)
        for blk in self.fno_blocks:
            z = blk(z, cond)
        z = self.refine(z, cond)
        return self.apply_anchor(self.head(z, cond), anchor_gfs, clim_h, resid_sd, hour_idx)


class SpatialCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, q_map: torch.Tensor, kv_map: torch.Tensor) -> torch.Tensor:
        B, C, H, W = q_map.shape
        q = q_map.flatten(2).transpose(1, 2)
        kv = kv_map.flatten(2).transpose(1, 2)
        out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        q = q + out
        q = q + self.ff(self.norm_ff(q))
        return q.transpose(1, 2).reshape(B, C, H, W)


class SpatialSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        h, _ = self.attn(self.norm1(t), self.norm1(t), self.norm1(t), need_weights=False)
        t = t + h
        t = t + self.ff(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class AndesCrossAttnUNet(BaseDownscaler):
    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 width: int = 48, drop_path: float = 0.10, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        w1 = ((int(width * 1.5)) // 8) * 8
        self.c_in = nn.Conv2d(coarse_ch + 3, w1, 3, padding=1)
        self.c_pos = nn.Parameter(torch.randn(1, w1, 17, 13) * 0.02)
        self.c_b1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.5, spatial_drop=spatial_drop * 0.5)
        self.c_proj_fine = nn.Conv2d(w1, width, 1)
        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        self.e0 = ResFiLMSEBlock(width, width, cond_dim, drop_path=drop_path * 0.3)
        self.down1 = nn.Conv2d(width, w1, 3, stride=2, padding=1)
        self.e1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.5, spatial_drop=spatial_drop)
        self.xattn1 = SpatialCrossAttention(w1, num_heads=4)
        w2 = width * 2
        self.down2 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.c_proj_w2 = nn.Conv2d(w1, w2, 1)
        self.mid_self = SpatialSelfAttention(w2, num_heads=4)
        self.mid_xattn = SpatialCrossAttention(w2, num_heads=4)
        self.mid_res = ResFiLMSEBlock(w2, w2, cond_dim, drop_path=drop_path, spatial_drop=spatial_drop)
        self.up1_fuse = nn.Conv2d(w2 + w1, w1, 1)
        self.d1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.4)
        self.up0_fuse = nn.Conv2d(w1 + width, width, 1)
        self.d0 = ResFiLMSEBlock(width, width, cond_dim)
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B = coarse.shape[0]
        cond = self.cond_enc(hour_idx, synoptic)
        hc = self.c_b1(F.silu(self.c_in(torch.cat([coarse, self._hour_map(hour_idx, 17, 13)], dim=1))) + self.c_pos, cond)
        hc_wrf = F.grid_sample(self.c_proj_fine(hc), self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        f0 = F.silu(self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1)))
        s0 = self.e0(f0, cond)
        s1 = self.xattn1(self.e1(F.silu(self.down1(s0)), cond), hc)
        m = self.mid_res(self.mid_xattn(self.mid_self(F.silu(self.down2(s1))), self.c_proj_w2(hc)), cond)
        u1 = self.d1(F.silu(self.up1_fuse(torch.cat([F.interpolate(m, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))), cond)
        u0 = self.d0(F.silu(self.up0_fuse(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))), cond)
        return self.apply_anchor(self.head(u0, cond), anchor_gfs, clim_h, resid_sd, hour_idx)


class AndesDilatedContextV2(BaseDownscaler):
    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 width: int = 56, drop_path: float = 0.10, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        self.c_in = nn.Conv2d(coarse_ch + 3, width, 3, padding=1)
        self.c_b1 = ResFiLMSEBlock(width, width, cond_dim, dilation=1, drop_path=drop_path * 0.5)
        self.c_b2 = ResFiLMSEBlock(width, width, cond_dim, dilation=2, drop_path=drop_path * 0.5)
        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        dils = (1, 2, 4, 8, 2, 1)
        self.blocks = nn.ModuleList([
            ResFiLMSEBlock(width, width, cond_dim, dilation=d, drop_path=drop_path * (i / len(dils)), spatial_drop=spatial_drop if i < 4 else 0.0)
            for i, d in enumerate(dils)
        ])
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B = coarse.shape[0]
        cond = self.cond_enc(hour_idx, synoptic)
        hc = self.c_b2(self.c_b1(F.silu(self.c_in(torch.cat([coarse, self._hour_map(hour_idx, 17, 13)], dim=1))), cond), cond)
        hc_wrf = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        z = F.silu(self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1)))
        for blk in self.blocks:
            z = blk(z, cond)
        return self.apply_anchor(self.head(z, cond), anchor_gfs, clim_h, resid_sd, hour_idx)


class AndesBiGRUTemporalUNet(BaseDownscaler):
    """
    Novel Spatio-Temporal BiGRU + 3-Scale ResUNet:
    Runs a Bidirectional GRU over the temporal GFS trajectory `(T_win, 4)` at every `(17, 13)`
    grid cell before spatial downscaling — directly modeling GFS->WRF diurnal phase lags and
    valley-breeze onset dynamics (inspired by Carhuancho et al. 2025 + modern UNet).
    """

    def __init__(self, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray,
                 n_lags: int = 5, width: int = 56, drop_path: float = 0.10, spatial_drop: float = 0.08, split_heads: bool = True) -> None:
        super().__init__(grid_np, static_np, syn_dim=syn_dim, cond_dim=48, static_lat_ch=6)
        cond_dim = 48
        self.n_lags = n_lags
        gru_h = 20
        self.temp_gru = nn.GRU(input_size=4, hidden_size=gru_h, num_layers=1, batch_first=True, bidirectional=True)
        self.c_in = nn.Conv2d(coarse_ch + gru_h * 2 + 3, width, 3, padding=1)
        self.c_b1 = ResFiLMSEBlock(width, width, cond_dim, dilation=1, drop_path=drop_path * 0.5)
        self.c_b2 = ResFiLMSEBlock(width, width, cond_dim, dilation=2, drop_path=drop_path * 0.5)

        in_fine = width + fine_ch + static_np.shape[0] + 6 + 3
        self.f_in = nn.Conv2d(in_fine, width, 3, padding=1)
        self.e0 = ResFiLMSEBlock(width, width, cond_dim, drop_path=drop_path * 0.3, spatial_drop=spatial_drop * 0.5)
        w1 = ((int(width * 1.5)) // 8) * 8
        self.down1 = nn.Conv2d(width, w1, 3, stride=2, padding=1)
        self.e1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.6, spatial_drop=spatial_drop)
        w2 = width * 2
        self.down2 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.mid1 = ResFiLMSEBlock(w2, w2, cond_dim, dilation=1, drop_path=drop_path, spatial_drop=spatial_drop)
        self.mid2 = ResFiLMSEBlock(w2, w2, cond_dim, dilation=2, drop_path=drop_path, spatial_drop=spatial_drop)
        self.up1_fuse = nn.Conv2d(w2 + w1, w1, 1)
        self.d1 = ResFiLMSEBlock(w1, w1, cond_dim, drop_path=drop_path * 0.5)
        self.up0_fuse = nn.Conv2d(w1 + width, width, 1)
        self.d0 = ResFiLMSEBlock(width, width, cond_dim)
        self.head = SplitOrSharedHead(width, cond_dim, split_heads=split_heads)

    def forward(self, coarse, fine, synoptic, anchor_gfs, clim_h, resid_sd, hour_idx):
        B, _, Hc, Wc = coarse.shape
        cond = self.cond_enc(hour_idx, synoptic)
        # Extract (B, n_lags, 4, 17, 13) -> (B*17*13, n_lags, 4) -> BiGRU -> center/final state
        seq = coarse[:, : self.n_lags * 4].reshape(B, self.n_lags, 4, Hc, Wc).permute(0, 3, 4, 1, 2).reshape(B * Hc * Wc, self.n_lags, 4)
        gru_out, _ = self.temp_gru(seq)
        mid_t = self.n_lags // 2 if self.n_lags >= 3 else -1
        temp_feat = gru_out[:, mid_t, :].reshape(B, Hc, Wc, -1).permute(0, 3, 1, 2).contiguous()

        hc = F.silu(self.c_in(torch.cat([coarse, temp_feat, self._hour_map(hour_idx, Hc, Wc)], dim=1)))
        hc = self.c_b2(self.c_b1(hc, cond), cond)
        hc_wrf = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)
        f0 = F.silu(self.f_in(torch.cat([hc_wrf, fine, self.static_feats.expand(B, -1, -1, -1), self.static_lat.expand(B, -1, -1, -1), self._hour_map(hour_idx, 70, 35)], dim=1)))
        s0 = self.e0(f0, cond)
        s1 = self.e1(F.silu(self.down1(s0)), cond)
        m = self.mid2(self.mid1(F.silu(self.down2(s1)), cond), cond)
        u1 = self.d1(F.silu(self.up1_fuse(torch.cat([F.interpolate(m, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))), cond)
        u0 = self.d0(F.silu(self.up0_fuse(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0], dim=1))), cond)
        return self.apply_anchor(self.head(u0, cond), anchor_gfs, clim_h, resid_sd, hour_idx)


# =============================================================================
# 5. Non-Neural Orthogonal Families (Ridge, 00Z Specialist, Subgrid Analogs, GPU XGBoost)
# =============================================================================

class PerHourPhysicsRidge:
    """Fast vectorized float64 per-hour per-pixel Ridge regression with recency decay."""

    def __init__(self, alpha: float = 45.0, halflife_days: float = 45.0) -> None:
        self.alpha = float(alpha)
        self.halflife_days = float(halflife_days)
        self.weights: dict[int, np.ndarray] = {}

    @staticmethod
    def _design(bundle: dict[str, Any]) -> np.ndarray:
        # Use (xg, dx_m1, vp, vpd, t_lapse, rh_lapse, spd, oro_lift, oro_cross) + bias: (N, 70, 35, F)
        f = bundle["fine"]  # (N, C, 70, 35)
        n_cur = 8 + (4 if f.shape[1] >= 25 else 0)
        sel = list(range(8)) + [n_cur + 0, n_cur + 1, n_cur + 3, n_cur + 4, n_cur + 5, n_cur + 6, n_cur + 7]
        X_pix = np.transpose(f[:, sel, :, :], (0, 2, 3, 1)).astype(np.float64)
        ones = np.ones((len(X_pix), 70, 35, 1), dtype=np.float64)
        return np.concatenate([X_pix, ones], axis=-1)

    def fit(self, bundle: dict[str, Any], Y: np.ndarray, times_str: np.ndarray) -> "PerHourPhysicsRidge":
        D = self._design(bundle)
        hrs = bundle["hours"]
        ep_h = times_to_epoch_hours(times_str)
        age_d = (ep_h.max() - ep_h).astype(np.float64) / 24.0
        sw = 2.0 ** (-age_d / self.halflife_days) if self.halflife_days > 0 else np.ones(len(Y), dtype=np.float64)
        Fdim = D.shape[-1]
        reg = np.eye(Fdim, dtype=np.float64) * self.alpha
        reg[-1, -1] = 1e-4

        for h in range(24):
            m = np.flatnonzero(hrs == h)
            if len(m) < 5:
                continue
            Xh = D[m].reshape(len(m), 2450, Fdim).transpose(1, 0, 2)  # (2450, Nh, F)
            Yh = Y[m].astype(np.float64).reshape(len(m), 2450, 4).transpose(1, 0, 2)
            wh = sw[m]
            wh = wh / wh.mean()
            Xw = Xh * np.sqrt(wh)[None, :, None]
            Yw = Yh * np.sqrt(wh)[None, :, None]
            XtX = np.einsum("pni,pnj->pij", Xw, Xw) + reg[None]
            XtY = np.einsum("pni,pnv->piv", Xw, Yw)
            self.weights[h] = np.linalg.solve(XtX, XtY).astype(np.float32)  # (2450, F, 4)
        return self

    def predict(self, bundle: dict[str, Any]) -> np.ndarray:
        D = self._design(bundle)
        hrs = bundle["hours"]
        out = np.zeros((len(hrs), 70, 35, 4), dtype=np.float32)
        for h in np.unique(hrs):
            m = np.flatnonzero(hrs == h)
            W = self.weights.get(int(h))
            if W is None:
                out[m] = bundle["xg"][m]
                continue
            Xh = D[m].reshape(len(m), 2450, -1).astype(np.float32)
            pred = np.einsum("npi,piv->npv", Xh, W).reshape(len(m), 70, 35, 4)
            out[m] = pred
        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        return out


class Specialist00ZRidge:
    """Dedicated 00 UTC daily WRF spin-up specialist (r=0.968 with GFS)."""

    def __init__(self, alpha: float = 25.0) -> None:
        self.alpha = float(alpha)
        self.W: np.ndarray | None = None

    @staticmethod
    def _design(bundle: dict[str, Any], idx: np.ndarray) -> np.ndarray:
        xg = bundle["xg"][idx].astype(np.float64)
        syn = bundle["synoptic"][idx, :4][:, None, None, :].repeat(70, 1).repeat(35, 2).astype(np.float64)
        ones = np.ones((len(idx), 70, 35, 1), dtype=np.float64)
        return np.concatenate([xg, syn, ones], axis=-1)

    def fit(self, bundle: dict[str, Any], Y: np.ndarray) -> "Specialist00ZRidge":
        m = np.flatnonzero(bundle["hours"] == 0)
        Xh = self._design(bundle, m).reshape(len(m), 2450, -1).transpose(1, 0, 2)
        Yh = Y[m].astype(np.float64).reshape(len(m), 2450, 4).transpose(1, 0, 2)
        Fdim = Xh.shape[-1]
        reg = np.eye(Fdim, dtype=np.float64) * self.alpha
        reg[-1, -1] = 1e-4
        XtX = np.einsum("pni,pnj->pij", Xh, Xh) + reg[None]
        XtY = np.einsum("pni,pnv->piv", Xh, Yh)
        self.W = np.linalg.solve(XtX, XtY).astype(np.float32)
        return self

    def predict(self, bundle: dict[str, Any], idx: np.ndarray) -> np.ndarray:
        Xh = self._design(bundle, idx).reshape(len(idx), 2450, -1).astype(np.float32)
        pred = np.einsum("npi,piv->npv", Xh, self.W).reshape(len(idx), 70, 35, 4)
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        return pred


class SubgridAnalogRefiner:
    """
    Upgraded fold-strict historical subgrid residual analogue refiner (generalizing R2's
    `mejoras.py` to use ALL prior fold training days + both wind U/V and RH fine residuals).
    """

    def __init__(self, k: int = 6) -> None:
        self.k = k
        self.an: np.ndarray | None = None
        self.hrs: np.ndarray | None = None
        self.fine_resid: np.ndarray | None = None
        self.am: np.ndarray | None = None
        self.asd: np.ndarray | None = None

    def fit(self, bundle: dict[str, Any], Y: np.ndarray, static: dict[str, np.ndarray], norm: FeatureNormalizer) -> "SubgridAnalogRefiner":
        X_raw = bundle["X_raw"]
        hrs = bundle["hours"]
        xg = bundle["xg"]
        # Subgrid residual after removing hourly GFS bias & cell mean inside each GFS cell
        resid = (Y - (xg + norm.gfs_bias[hrs])).astype(np.float32)
        glat, glon = static["gfs_lats"], static["gfs_lons"]
        wlat, wlon = static["wrf_lats"], static["wrf_lons"]
        latidx = np.abs(glat[:, None] - wlat).argmin(0)
        lonidx = np.abs(glon[:, None] - wlon).argmin(0)
        cells = (latidx[:, None] * len(glon) + lonidx[None, :]).ravel()
        _, inv = np.unique(cells, return_inverse=True)

        flat = resid.reshape(len(Y), 2450, 4).copy()
        for cid in np.unique(inv):
            mask = inv == cid
            flat[:, mask, :] -= flat[:, mask, :].mean(axis=1, keepdims=True)
        self.fine_resid = flat.reshape(len(Y), 70, 35, 4).astype(np.float16)
        self.hrs = hrs.astype(np.int16)
        self.am = X_raw.mean(axis=(0, 1, 2)).astype(np.float32)
        self.asd = np.maximum(X_raw.std(axis=(0, 1, 2)), 1e-3).astype(np.float32)
        self.an = np.clip((X_raw - self.am) / self.asd, -8.0, 8.0).astype(np.float16)
        return self

    def predict_residual(self, bundle: dict[str, Any]) -> np.ndarray:
        X_raw = bundle["X_raw"]
        hrs = bundle["hours"]
        an_q = np.clip((X_raw - self.am) / self.asd, -8.0, 8.0).astype(np.float32)
        an_db = self.an.astype(np.float32)
        out = np.zeros((len(hrs), 70, 35, 4), dtype=np.float32)
        for i in range(len(hrs)):
            ids = np.flatnonzero(self.hrs == hrs[i])
            if len(ids) == 0:
                continue
            d = np.mean((an_db[ids] - an_q[i]) ** 2, axis=(1, 2, 3))
            kk = min(self.k, len(ids))
            chosen = np.argsort(d, kind="stable")[:kk]
            w = 1.0 / (1.0 + d[chosen])
            w /= w.sum()
            out[i] = np.sum(self.fine_resid[ids[chosen]].astype(np.float32) * w[:, None, None, None], axis=0)
        return out


class XGBoostGPUDownscaler:
    """
    Orthogonal Tree-Based Paradigm: GPU XGBoost (`tree_method='hist'`, `device='cuda'`)
    predicting `Y - anchor_gfs` across all 2,450 Andean pixels from stationary physical +
    topographic features. Captures sharp elevation/frost/orographic thresholds that CNNs smooth out!
    """

    def __init__(
        self,
        max_rows: int = 1_200_000,
        n_estimators: int = 450,
        max_depth: int = 8,
        lr: float = 0.05,
        seed: int = 42,
        device_str: str = "cuda",
    ) -> None:
        self.max_rows = max_rows
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.seed = seed
        self.device_str = device_str
        self.models: list[Any] = []

    @staticmethod
    def _pixel_features(bundle: dict[str, Any], norm: FeatureNormalizer, row_idx: np.ndarray | None = None) -> np.ndarray:
        sl = slice(None) if row_idx is None else row_idx
        fine = bundle["fine"][sl]  # (N, Cf, 70, 35)
        N = len(fine)
        hrs = bundle["hours"][sl]
        ang = 2.0 * np.pi * hrs.astype(np.float32) / 24.0
        sin_h = np.broadcast_to(np.sin(ang)[:, None, None, None], (N, 1, 70, 35))
        cos_h = np.broadcast_to(np.cos(ang)[:, None, None, None], (N, 1, 70, 35))
        is_00 = np.broadcast_to((hrs == 0).astype(np.float32)[:, None, None, None], (N, 1, 70, 35))
        stat = np.broadcast_to(bundle["static_feats"][None], (N, 13, 70, 35))
        clim_diff = (norm.clim[hrs] - (bundle["xg"][sl] + norm.gfs_bias[hrs])).transpose(0, 3, 1, 2)
        feat = np.concatenate([fine, stat, clim_diff, sin_h, cos_h, is_00], axis=1)  # (N, F, 70, 35)
        return np.transpose(feat, (0, 2, 3, 1)).reshape(-1, feat.shape[1]).astype(np.float32)

    def fit(self, bundle: dict[str, Any], Y: np.ndarray, times_str: np.ndarray, norm: FeatureNormalizer, recency_halflife: float = 45.0) -> "XGBoostGPUDownscaler":
        if not HAS_XGB:
            raise RuntimeError("xgboost not installed")
        rng = np.random.default_rng(self.seed)
        N = len(Y)
        hrs = bundle["hours"]
        ep_h = times_to_epoch_hours(times_str)
        age_d = (ep_h.max() - ep_h).astype(np.float64) / 24.0
        wt_h = (2.0 ** (-age_d / recency_halflife)) if recency_halflife > 0 else np.ones(N, dtype=np.float64)

        # Sample pixels uniformly per hour to stay lean in RAM while seeing EVERY training hour!
        px_per_hour = min(2450, max(128, self.max_rows // max(1, N)))
        X_chunks, Y_chunks, W_chunks = [], [], []
        anchor = bundle["xg"] + norm.gfs_bias[hrs]
        resid_all = (Y - anchor).astype(np.float32)
        stat_flat = bundle["static_feats"].reshape(13, 2450).T  # (2450, 13)

        for i in range(N):
            px = rng.choice(2450, size=px_per_hour, replace=False) if px_per_hour < 2450 else np.arange(2450)
            fi = bundle["fine"][i].reshape(-1, 2450).T[px]
            si = stat_flat[px]
            cd = (norm.clim[hrs[i]] - anchor[i]).reshape(2450, 4)[px]
            ang = 2.0 * np.pi * float(hrs[i]) / 24.0
            hf = np.repeat(np.array([[math.sin(ang), math.cos(ang), 1.0 if hrs[i] == 0 else 0.0]], dtype=np.float32), len(px), axis=0)
            X_chunks.append(np.concatenate([fi, si, cd, hf], axis=1))
            Y_chunks.append(resid_all[i].reshape(2450, 4)[px])
            W_chunks.append(np.full(len(px), float(wt_h[i]), dtype=np.float32))

        X_mat = np.concatenate(X_chunks, axis=0)
        Y_mat = np.concatenate(Y_chunks, axis=0)
        W_vec = np.concatenate(W_chunks, axis=0)
        del X_chunks, Y_chunks, W_chunks

        self.models = []
        for v in range(4):
            model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.lr,
                subsample=0.80,
                colsample_bytree=0.75,
                reg_lambda=5.0,
                reg_alpha=0.5,
                min_child_weight=20.0,
                tree_method="hist",
                device=self.device_str,
                random_state=self.seed + v * 17,
                n_jobs=4,
            )
            model.fit(X_mat, Y_mat[:, v], sample_weight=W_vec, verbose=False)
            self.models.append(model)
        del X_mat, Y_mat, W_vec
        gc.collect()
        return self

    def predict(self, bundle: dict[str, Any], norm: FeatureNormalizer, chunk_hours: int = 32) -> np.ndarray:
        N = len(bundle["hours"])
        out = np.zeros((N, 70, 35, 4), dtype=np.float32)
        anchor = bundle["xg"] + norm.gfs_bias[bundle["hours"]]
        for s in range(0, N, chunk_hours):
            e = min(s + chunk_hours, N)
            idx = np.arange(s, e)
            X_mat = self._pixel_features(bundle, norm, idx)
            for v in range(4):
                pred_r = self.models[v].predict(X_mat).reshape(e - s, 70, 35)
                out[s:e, :, :, v] = anchor[s:e, :, :, v] + pred_r
        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        return out


# =============================================================================
# 6. Neural Trainer & Fold Manager
# =============================================================================

@dataclass
class TrainConfig:
    arch: str = "unet_split"
    width: int = 56
    depth: int = 4
    epochs: int = 18
    batch_size: int = 64
    lr: float = 1.8e-3
    weight_decay: float = 2.5e-2
    drop_path: float = 0.10
    spatial_drop: float = 0.08
    ema_decay: float = 0.988
    noise_std: float = 0.05
    mixup_prob: float = 0.55
    mixup_alpha: float = 0.45
    grad_weight: float = 0.0
    var_boost: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    recency_halflife_days: float = 45.0
    anchor_halflife_days: float = 60.0
    hour3_boost: float = 1.0
    window_mode: str = "bidir5"
    use_diurnal_ctx: bool = False
    split_heads: bool = True
    seed: int = 42


def build_model(cfg: TrainConfig, coarse_ch: int, fine_ch: int, syn_dim: int, n_lags: int, grid_np: np.ndarray, static_np: np.ndarray) -> nn.Module:
    if cfg.arch == "unet_split":
        return AndesUNetFiLMv4(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    if cfg.arch == "convnextv2_unet":
        return AndesConvNeXtV2UNet(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    if cfg.arch == "tfno_hybrid":
        return AndesTFNOHybrid(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, depth=cfg.depth, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    if cfg.arch == "cross_attn_unet":
        return AndesCrossAttnUNet(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    if cfg.arch == "dilated_context":
        return AndesDilatedContextV2(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    if cfg.arch == "bigru_st_unet":
        return AndesBiGRUTemporalUNet(coarse_ch, fine_ch, syn_dim, grid_np, static_np, n_lags=n_lags, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop, split_heads=cfg.split_heads)
    raise ValueError(f"Unknown arch: {cfg.arch}")


def compute_sample_weights(times_str: np.ndarray, cfg: TrainConfig) -> np.ndarray:
    w = np.ones(len(times_str), dtype=np.float32)
    if cfg.recency_halflife_days > 0.0:
        ep_h = times_to_epoch_hours(times_str)
        age_d = (ep_h.max() - ep_h).astype(np.float32) / 24.0
        w *= (2.0 ** (-age_d / cfg.recency_halflife_days)).astype(np.float32)
    if cfg.hour3_boost != 1.0:
        hrs = np.array([int(s[-2:]) for s in times_str], dtype=np.int64)
        w *= np.where((hrs % 3) == 0, cfg.hour3_boost, 1.0).astype(np.float32)
    w /= w.mean()
    return w


@torch.no_grad()
def predict_neural(model: nn.Module, data_t: dict[str, np.ndarray], resid_sd: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    N = len(data_t["hours"])
    rsd = torch.tensor(resid_sd, dtype=torch.float32, device=device)
    amp_en, amp_dt, _ = get_amp_config(device)
    out = []
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        c = torch.from_numpy(data_t["coarse"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
        f = torch.from_numpy(data_t["fine"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
        syn = torch.from_numpy(data_t["synoptic"][s:e]).to(device, non_blocking=True)
        ag = torch.from_numpy(data_t["anchor_gfs"][s:e]).to(device, non_blocking=True)
        cl = torch.from_numpy(data_t["clim_h"][s:e]).to(device, non_blocking=True)
        hr = torch.from_numpy(data_t["hours"][s:e]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_en):
            pred = model(c, f, syn, ag, cl, rsd, hr)
        p = pred.float().cpu().numpy()
        p[..., 0] = np.clip(p[..., 0], 0.0, 100.0)
        out.append(p)
    return np.concatenate(out, axis=0).astype(np.float32)


def train_neural_fold(
    cfg: TrainConfig,
    tr_bundle: dict[str, Any],
    Y_tr: np.ndarray,
    t_tr: np.ndarray,
    norm: FeatureNormalizer,
    va_bundle: dict[str, Any] | None = None,
    Y_va: np.ndarray | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp_en, amp_dt, use_scaler = get_amp_config(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if dev.type == "cuda" else None

    tr_t = norm.transform(tr_bundle, half_inputs=True)
    va_t = norm.transform(va_bundle, half_inputs=True) if va_bundle is not None else None

    model = build_model(
        cfg,
        tr_t["coarse"].shape[1],
        tr_t["fine"].shape[1],
        tr_t["synoptic"].shape[1],
        tr_bundle["n_lags"],
        tr_bundle["grid"],
        tr_bundle["static_feats"],
    ).to(dev)
    ema = ModelEMA(model, decay=cfg.ema_decay)
    criterion = OfficialSkillLoss(grad_weight=cfg.grad_weight, var_boost=cfg.var_boost).to(dev)

    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "gate" in name or "gamma" in name or "static_lat" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": cfg.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(0.9, 0.99),
    )

    N_tr = len(Y_tr)
    steps_per_ep = int(np.ceil(N_tr / cfg.batch_size))
    sched = make_cosine_warmup_scheduler(opt, total_steps=cfg.epochs * steps_per_ep, warmup_frac=0.08, min_lr_ratio=0.02)

    hrs_np = tr_t["hours"]
    by_hour = [np.flatnonzero(hrs_np == h) for h in range(24)]

    c_gpu = torch.from_numpy(tr_t["coarse"]).to(dev)
    f_gpu = torch.from_numpy(tr_t["fine"]).to(dev)
    s_gpu = torch.from_numpy(tr_t["synoptic"]).to(dev)
    ag_gpu = torch.from_numpy(tr_t["anchor_gfs"]).to(dev)
    cl_gpu = torch.from_numpy(tr_t["clim_h"]).to(dev)
    h_gpu = torch.from_numpy(hrs_np).to(dev)
    del tr_t
    y_gpu = torch.from_numpy(np.ascontiguousarray(Y_tr, dtype=np.float32)).to(dev)
    rsd_gpu = torch.tensor(norm.resid_sd, dtype=torch.float32, device=dev)
    sw_np = compute_sample_weights(t_tr, cfg)
    use_sw = cfg.recency_halflife_days > 0.0 or cfg.hour3_boost != 1.0
    sw_gpu = torch.from_numpy(sw_np).to(dev) if use_sw else None

    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()

    for _ in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        for s in range(0, N_tr, cfg.batch_size):
            b_np = perm[s : s + cfg.batch_size]
            idx = torch.from_numpy(b_np).to(dev)
            cb = c_gpu[idx].float()
            fb = f_gpu[idx].float()
            sb = s_gpu[idx]
            agb = ag_gpu[idx]
            clb = cl_gpu[idx]
            hb = h_gpu[idx]
            yb = y_gpu[idx]
            wb = sw_gpu[idx] if sw_gpu is not None else None

            if cfg.mixup_prob > 0.0 and rng.random() < cfg.mixup_prob:
                b_hrs = hrs_np[b_np]
                partner_np = np.array([by_hour[h][rng.integers(len(by_hour[h]))] for h in b_hrs], dtype=np.int64)
                p_idx = torch.from_numpy(partner_np).to(dev)
                lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                cb = lam * cb + (1.0 - lam) * c_gpu[p_idx].float()
                fb = lam * fb + (1.0 - lam) * f_gpu[p_idx].float()
                sb = lam * sb + (1.0 - lam) * s_gpu[p_idx]
                agb = lam * agb + (1.0 - lam) * ag_gpu[p_idx]
                yb = lam * yb + (1.0 - lam) * y_gpu[p_idx]
                if wb is not None:
                    wb = lam * wb + (1.0 - lam) * sw_gpu[p_idx]

            if cfg.noise_std > 0.0:
                cb = cb + torch.randn_like(cb) * cfg.noise_std
                fb = fb + torch.randn_like(fb) * cfg.noise_std

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_en):
                pred = model(cb, fb, sb, agb, clb, rsd_gpu, hb)
                loss = criterion(pred, yb, wb)

            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()
            ema.update(model)

    elapsed = time.perf_counter() - t0
    final_state_fp16 = {k: (v.detach().cpu().half() if v.dtype == torch.float32 else v.detach().cpu()) for k, v in ema.module.state_dict().items()}
    final_pred = None
    final_metrics = None
    if va_t is not None and Y_va is not None:
        final_pred = predict_neural(ema.module, va_t, norm.resid_sd, dev)
        final_metrics = evaluate_official(final_pred, Y_va, va_t["hours"])

    del c_gpu, f_gpu, s_gpu, ag_gpu, cl_gpu, h_gpu, y_gpu, model, ema, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "final_pred": final_pred,
        "final_metrics": final_metrics,
        "state_fp16": final_state_fp16,
        "elapsed_s": round(elapsed, 2),
    }


def prepare_fold(
    X: np.ndarray,
    Y: np.ndarray,
    times: np.ndarray,
    static: dict[str, np.ndarray],
    start: str,
    stop: str,
    window_mode: str = "bidir5",
    use_diurnal_ctx: bool = False,
    anchor_halflife_days: float = 60.0,
) -> dict[str, Any]:
    tr_idx = np.flatnonzero(times < start)
    va_idx = np.flatnonzero((times >= start) & (times < stop))
    tr_b = build_feature_bundle(X[tr_idx], times[tr_idx], static, window_mode=window_mode, use_diurnal_ctx=use_diurnal_ctx)
    va_b = build_feature_bundle(X[va_idx], times[va_idx], static, window_mode=window_mode, use_diurnal_ctx=use_diurnal_ctx)
    Y_tr, t_tr = Y[tr_idx], times[tr_idx]
    Y_va, t_va = Y[va_idx], times[va_idx]
    norm = FeatureNormalizer().fit(tr_b, Y_tr, t_tr, anchor_halflife_days=anchor_halflife_days)
    return {"tr_b": tr_b, "va_b": va_b, "Y_tr": Y_tr, "t_tr": t_tr, "Y_va": Y_va, "t_va": t_va, "norm": norm}


# =============================================================================
# 7. Stage 1: Karpathy AutoResearch Loop (Keep/Discard on 2-Fold June CV)
# =============================================================================

def run_autoresearch_loop(
    X: np.ndarray,
    Y: np.ndarray,
    times: np.ndarray,
    static: dict[str, np.ndarray],
    out_dir: Path,
    dev: torch.device,
    dry_run: bool = False,
) -> TrainConfig:
    print("\n" + "=" * 78, flush=True)
    print("STAGE 1 · KARPATHY AUTORESEARCH LOOP (2-Fold June Strict Chronological CV)", flush=True)
    print("=" * 78, flush=True)

    base_ep = 2 if dry_run else 18
    base_w = 24 if dry_run else 56
    best_cfg = TrainConfig(arch="unet_split", width=base_w, epochs=base_ep, window_mode="bidir5", recency_halflife_days=45.0, anchor_halflife_days=60.0)

    hypotheses: list[tuple[str, dict[str, Any]]] = [
        ("H0_base_split_ep18", {}),
        ("H1_shared_head", {"split_heads": False}),
        ("H2_diurnal_ctx", {"use_diurnal_ctx": True}),
        ("H3_rec30_anc45", {"recency_halflife_days": 30.0, "anchor_halflife_days": 45.0}),
        ("H4_sharp_ep16_mix70", {"epochs": max(2, base_ep - 2), "mixup_prob": 0.70, "mixup_alpha": 0.50}),
        ("H5_uv_boost", {"var_boost": (1.0, 1.0, 1.25, 1.35)}),
        ("H6_grad_phys015", {"grad_weight": 0.015}),
        ("H7_bidir7", {"window_mode": "bidir7"}),
        ("H8_stronger_reg_ep22", {"epochs": max(2, base_ep + 4), "weight_decay": 3.5e-2, "drop_path": 0.14, "spatial_drop": 0.10}),
    ]
    if dry_run:
        hypotheses = hypotheses[:2]

    tsv_path = out_dir / "results.tsv"
    if not tsv_path.exists():
        tsv_path.write_text("exp_id\tstatus\tmean_jun\tjun01\tjun16\tRH\tT\tU\tV\tsec\tchanges\n", encoding="utf-8")

    best_score = -1e9
    jun_folds = (("jun_01_15", "2024060100", "2024061600"), ("jun_16_30", "2024061600", "2024070100"))
    fold_cache: dict[tuple[str, str, bool, float], dict[str, Any]] = {}

    for exp_id, delta in hypotheses:
        cand_dict = asdict(best_cfg)
        cand_dict.update(delta)
        cand = TrainConfig(**cand_dict)

        scores, rmses, secs = [], [], []
        for fname, start, stop in jun_folds:
            ckey = (fname, cand.window_mode, cand.use_diurnal_ctx, cand.anchor_halflife_days)
            if ckey not in fold_cache:
                # Keep cache tiny (max 2 folds in RAM)
                if len(fold_cache) >= 2:
                    fold_cache.clear()
                    gc.collect()
                fold_cache[ckey] = prepare_fold(
                    X, Y, times, static, start, stop,
                    window_mode=cand.window_mode,
                    use_diurnal_ctx=cand.use_diurnal_ctx,
                    anchor_halflife_days=cand.anchor_halflife_days,
                )
            fd = fold_cache[ckey]
            res = train_neural_fold(cand, fd["tr_b"], fd["Y_tr"], fd["t_tr"], fd["norm"], fd["va_b"], fd["Y_va"], device=dev)
            scores.append(res["final_metrics"]["skill_3h"])
            rmses.append(res["final_metrics"]["rmse_3h_arr"])
            secs.append(res["elapsed_s"])

        mean_jun = float(np.mean(scores))
        mean_rmse = np.mean(rmses, axis=0)
        tot_sec = sum(secs)

        if best_score < -1e8 or mean_jun > best_score + 0.0003:
            status = "KEEP"
            best_score = mean_jun
            best_cfg = cand
        else:
            status = "DISCARD"

        line = (
            f"{exp_id}\t{status}\t{mean_jun:.5f}\t{scores[0]:.5f}\t{scores[1]:.5f}\t"
            f"{mean_rmse[0]:.3f}\t{mean_rmse[1]:.3f}\t{mean_rmse[2]:.3f}\t{mean_rmse[3]:.3f}\t"
            f"{tot_sec:.1f}\t{json.dumps(delta)}\n"
        )
        with tsv_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(
            f"  [{status:7s}] {exp_id:22s} | mean_jun={mean_jun:.5f} (jun01={scores[0]:.5f}, jun16={scores[1]:.5f}) "
            f"| RMSE=[{mean_rmse[0]:.2f}, {mean_rmse[1]:.3f}, {mean_rmse[2]:.3f}, {mean_rmse[3]:.3f}] | {tot_sec:.1f}s",
            flush=True,
        )

    fold_cache.clear()
    gc.collect()
    (out_dir / "winning_recipe.json").write_text(json.dumps(asdict(best_cfg), indent=2), encoding="utf-8")
    print(f"\n>>> AutoResearch Winner (mean_jun={best_score:.5f}): {asdict(best_cfg)}", flush=True)
    return best_cfg


# =============================================================================
# 8. Stage 2: 7-Family Multi-Paradigm 3-Fold CV + LOFO Stacking + Full-Train Refit
# =============================================================================

def run_full_ensemble_pipeline(
    win_cfg: TrainConfig,
    X: np.ndarray,
    Y: np.ndarray,
    times: np.ndarray,
    X_te: np.ndarray,
    t_te: np.ndarray,
    static: dict[str, np.ndarray],
    sample_sub_path: Path,
    out_dir: Path,
    dev: torch.device,
    dry_run: bool = False,
) -> None:
    print("\n" + "=" * 78, flush=True)
    print("STAGE 2 · 7-FAMILY MULTI-PARADIGM 3-FOLD CV + LOFO-SLSQP + FULL REFIT", flush=True)
    print("=" * 78, flush=True)

    cache_dir = out_dir / "fold_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    seeds = (42,) if dry_run else (42, 2026)
    neural_specs = [
        ("unet_split", win_cfg.width, 1.0),
        ("convnextv2_unet", win_cfg.width, 1.0),
        ("tfno_hybrid", win_cfg.width, 1.0),
        ("cross_attn_unet", max(24, min(48, win_cfg.width)), 0.8),
        ("dilated_context", win_cfg.width, 1.0),
        ("bigru_st_unet", win_cfg.width, 0.9),
    ]
    if dry_run:
        neural_specs = neural_specs[:2]

    model_names = [n for n, _, _ in neural_specs] + ["physics_ridge"]
    use_xgb = HAS_XGB and not dry_run
    if use_xgb:
        model_names.append("xgb_gpu")

    oof_preds: dict[str, dict[str, np.ndarray]] = {f: {} for f, _, _ in CHRONO_FOLDS}
    spec00_oof: dict[str, np.ndarray] = {}
    analog_oof: dict[str, np.ndarray] = {}
    val_targets: dict[str, np.ndarray] = {}
    val_hours: dict[str, np.ndarray] = {}
    family_scores: dict[str, dict[str, Any]] = {m: {} for m in model_names + ["spec00_ridge"]}

    for fname, start, stop in CHRONO_FOLDS:
        print(f"\n--- Chronological Fold: {fname} ({start}..{stop}) ---", flush=True)
        fd = prepare_fold(
            X, Y, times, static, start, stop,
            window_mode=win_cfg.window_mode,
            use_diurnal_ctx=win_cfg.use_diurnal_ctx,
            anchor_halflife_days=win_cfg.anchor_halflife_days,
        )
        val_targets[fname] = fd["Y_va"]
        val_hours[fname] = fd["va_b"]["hours"]

        # 1. Per-Hour Physics Ridge
        r_p = cache_dir / f"{fname}_physics_ridge.npz"
        if r_p.exists():
            p_r = np.load(r_p)["pred"]
        else:
            p_r = PerHourPhysicsRidge(alpha=45.0, halflife_days=win_cfg.recency_halflife_days).fit(fd["tr_b"], fd["Y_tr"], fd["t_tr"]).predict(fd["va_b"])
            np.savez_compressed(r_p, pred=p_r)
        oof_preds[fname]["physics_ridge"] = p_r
        family_scores["physics_ridge"][fname] = evaluate_official(p_r, fd["Y_va"], fd["va_b"]["hours"])
        print(f"  {'physics_ridge':18s} | skill_3h={family_scores['physics_ridge'][fname]['skill_3h']:.5f} | rmse={family_scores['physics_ridge'][fname]['rmse_3h']}", flush=True)

        # 2. 00 UTC Specialist Ridge
        s0_p = cache_dir / f"{fname}_spec00_ridge.npz"
        va_00 = np.flatnonzero(fd["va_b"]["hours"] == 0)
        if s0_p.exists():
            p_00 = np.load(s0_p)["pred"]
        else:
            p_00 = Specialist00ZRidge(alpha=25.0).fit(fd["tr_b"], fd["Y_tr"]).predict(fd["va_b"], va_00)
            np.savez_compressed(s0_p, pred=p_00)
        spec00_oof[fname] = p_00
        family_scores["spec00_ridge"][fname] = evaluate_official(p_00, fd["Y_va"][va_00], fd["va_b"]["hours"][va_00])
        print(f"  {'spec00_ridge':18s} | skill_00z={family_scores['spec00_ridge'][fname]['skill_00z']:.5f} | rmse00={family_scores['spec00_ridge'][fname]['rmse_00z']}", flush=True)

        # 3. Subgrid Historical Analogs (fold-strict)
        an_p = cache_dir / f"{fname}_subgrid_analogs.npz"
        if an_p.exists():
            analog_oof[fname] = np.load(an_p)["resid"]
        else:
            analog_oof[fname] = SubgridAnalogRefiner(k=6).fit(fd["tr_b"], fd["Y_tr"], static, fd["norm"]).predict_residual(fd["va_b"])
            np.savez_compressed(an_p, resid=analog_oof[fname])

        # 4. Orthogonal GPU XGBoost Downscaler
        if use_xgb:
            x_p = cache_dir / f"{fname}_xgb_gpu.npz"
            if x_p.exists():
                p_x = np.load(x_p)["pred"]
            else:
                t_x0 = time.perf_counter()
                xm = XGBoostGPUDownscaler(
                    max_rows=1_200_000, n_estimators=450, max_depth=8, lr=0.05, seed=42,
                    device_str="cuda" if dev.type == "cuda" else "cpu",
                ).fit(fd["tr_b"], fd["Y_tr"], fd["t_tr"], fd["norm"], recency_halflife=win_cfg.recency_halflife_days)
                p_x = xm.predict(fd["va_b"], fd["norm"])
                np.savez_compressed(x_p, pred=p_x)
                print(f"    (xgb_gpu trained in {time.perf_counter()-t_x0:.1f}s)", flush=True)
            oof_preds[fname]["xgb_gpu"] = p_x
            family_scores["xgb_gpu"][fname] = evaluate_official(p_x, fd["Y_va"], fd["va_b"]["hours"])
            print(f"  {'xgb_gpu':18s} | skill_3h={family_scores['xgb_gpu'][fname]['skill_3h']:.5f} | rmse={family_scores['xgb_gpu'][fname]['rmse_3h']}", flush=True)

        # 5. All 6 Neural Families (Multi-Seed Bagged per Family!)
        for arch_name, w_arch, lr_mult in neural_specs:
            f_p = cache_dir / f"{fname}_{arch_name}.npz"
            if f_p.exists():
                p_fam = np.load(f_p)["pred"]
            else:
                seed_preds = []
                tot_s = 0.0
                for sd in seeds:
                    c_dict = asdict(win_cfg)
                    c_dict.update(arch=arch_name, width=w_arch, lr=win_cfg.lr * lr_mult, seed=sd)
                    res = train_neural_fold(TrainConfig(**c_dict), fd["tr_b"], fd["Y_tr"], fd["t_tr"], fd["norm"], fd["va_b"], fd["Y_va"], device=dev)
                    seed_preds.append(res["final_pred"])
                    tot_s += res["elapsed_s"]
                p_fam = np.mean(seed_preds, axis=0).astype(np.float32)
                np.savez_compressed(f_p, pred=p_fam)
                print(f"    ({arch_name} {len(seeds)} seeds in {tot_s:.1f}s)", flush=True)
            oof_preds[fname][arch_name] = p_fam
            family_scores[arch_name][fname] = evaluate_official(p_fam, fd["Y_va"], fd["va_b"]["hours"])
            print(f"  {arch_name:18s} | skill_3h={family_scores[arch_name][fname]['skill_3h']:.5f} | rmse={family_scores[arch_name][fname]['rmse_3h']}", flush=True)

        del fd
        gc.collect()

    # --- Strictly Out-of-Fold Leave-One-Fold-Out (LOFO) Regime Stacking ---
    print("\n=== STRICT LEAVE-ONE-FOLD-OUT (LOFO) MULTI-PARADIGM ENSEMBLE ===", flush=True)
    for m in model_names:
        sc = [family_scores[m][f]["skill_3h"] for f, _, _ in CHRONO_FOLDS]
        print(f"  SINGLE {m:16s} | 3fold={np.mean(sc):.5f} | may={sc[0]:.5f} | jun01={sc[1]:.5f} | jun16={sc[2]:.5f}", flush=True)

    ens_report: dict[str, Any] = {}
    analog_alphas_lofo = []
    for fname, _, _ in CHRONO_FOLDS:
        Y_va = val_targets[fname]
        hrs_va = val_hours[fname]
        m0 = hrs_va == 0
        other = [f for f, _, _ in CHRONO_FOLDS if f != fname]

        Y_o = np.concatenate([val_targets[f][(val_hours[f] % 3) == 0] for f in other], axis=0)
        H_o = np.concatenate([val_hours[f][(val_hours[f] % 3) == 0] for f in other], axis=0)
        P_o = [np.concatenate([oof_preds[f][m][(val_hours[f] % 3) == 0] for f in other], axis=0) for m in model_names]
        mn0_o, m0_o = H_o != 0, H_o == 0

        w_n0, blend_n0_o = optimize_simplex_weights([p[mn0_o] for p in P_o], Y_o[mn0_o], l2_reg=2e-3)
        P_o0 = [p[m0_o] for p in P_o] + [np.concatenate([spec00_oof[f] for f in other], axis=0)]
        w_00, _ = optimize_simplex_weights(P_o0, Y_o[m0_o], l2_reg=2e-3)

        # Tune mild subgrid analog residual weight strictly on OTHER folds (03-21Z, U & V only)
        an_o = np.concatenate([analog_oof[f][(val_hours[f] % 3) == 0] for f in other], axis=0)[mn0_o]
        best_a = np.zeros(4, dtype=np.float64)
        for v in (0, 2, 3):
            err = Y_o[mn0_o][..., v] - blend_n0_o[..., v]
            av = an_o[..., v]
            denom = float(np.mean(av * av)) + 1e-8
            best_a[v] = float(np.clip(np.mean(err * av) / denom, 0.0, 0.25))
        analog_alphas_lofo.append(best_a)

        p_lofo = np.zeros_like(Y_va, dtype=np.float64)
        for mi, m in enumerate(model_names):
            p_lofo[~m0] += oof_preds[fname][m][~m0].astype(np.float64) * w_n0[mi][None, None, None, :]
            p_lofo[m0] += oof_preds[fname][m][m0].astype(np.float64) * w_00[mi][None, None, None, :]
        p_lofo[m0] += spec00_oof[fname].astype(np.float64) * w_00[-1][None, None, None, :]
        p_lofo[~m0] += analog_oof[fname][~m0].astype(np.float64) * best_a[None, None, None, :]
        p_lofo[..., 0] = np.clip(p_lofo[..., 0], 0.0, 100.0)

        m_lofo = evaluate_official(p_lofo.astype(np.float32), Y_va, hrs_va)
        ens_report[fname] = {"lofo": m_lofo, "w_n0": np.round(w_n0, 4).tolist(), "w_00": np.round(w_00, 4).tolist(), "analog_alpha": np.round(best_a, 4).tolist()}
        print(
            f"  LOFO {fname:10s} | skill_3h={m_lofo['skill_3h']:.5f} | RMSE={m_lofo['rmse_3h']} | 00Z={m_lofo['rmse_00z']}",
            flush=True,
        )

    m3_all = float(np.mean([ens_report[f]["lofo"]["skill_3h"] for f, _, _ in CHRONO_FOLDS]))
    j01 = ens_report["jun_01_15"]["lofo"]["skill_3h"]
    j16 = ens_report["jun_16_30"]["lofo"]["skill_3h"]
    print(f"\n>>> FINAL 3-FOLD LOFO MEAN = {m3_all:.5f}", flush=True)
    print(f">>> VS R2+RH/UV: jun01={j01:.5f} (R2: {R2_BENCHMARK['jun_01_15']:.5f}, delta={j01-R2_BENCHMARK['jun_01_15']:+.5f}) | "
          f"jun16={j16:.5f} (R2: {R2_BENCHMARK['jun_16_30']:.5f}, delta={j16-R2_BENCHMARK['jun_16_30']:+.5f})", flush=True)

    # Fit final ensemble weights on ALL 3 OOF folds combined for test deployment!
    Y_all = np.concatenate([val_targets[f][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0)
    H_all = np.concatenate([val_hours[f][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0)
    P_all = [np.concatenate([oof_preds[f][m][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0) for m in model_names]
    mn0_a, m0_a = H_all != 0, H_all == 0
    w_n0_final, _ = optimize_simplex_weights([p[mn0_a] for p in P_all], Y_all[mn0_a], l2_reg=2e-3)
    w_00_final, _ = optimize_simplex_weights(
        [p[m0_a] for p in P_all] + [np.concatenate([spec00_oof[f] for f, _, _ in CHRONO_FOLDS], axis=0)],
        Y_all[m0_a],
        l2_reg=2e-3,
    )
    analog_alpha_final = np.mean(analog_alphas_lofo, axis=0)

    cv_summary = {
        "winning_recipe": asdict(win_cfg),
        "model_names": model_names,
        "three_fold_lofo_mean": m3_all,
        "vs_r2_benchmark": {"jun_01_15": j01, "jun_16_30": j16, "r2_jun01": R2_BENCHMARK["jun_01_15"], "r2_jun16": R2_BENCHMARK["jun_16_30"]},
        "folds": ens_report,
        "final_weights_n0": np.round(w_n0_final, 4).tolist(),
        "final_weights_00": np.round(w_00_final, 4).tolist(),
        "final_analog_alpha": np.round(analog_alpha_final, 4).tolist(),
    }
    (out_dir / "cv_report.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")

    # --- FULL-TRAIN REFIT (100% of train.npz: Feb 18 -> Jun 30) & KAGGLE SUBMISSION ---
    print("\n=== FULL-TRAIN REFIT (100% train.npz -> Test Jul-Aug + Portable Bundle) ===", flush=True)
    full_tr_b = build_feature_bundle(X, times, static, window_mode=win_cfg.window_mode, use_diurnal_ctx=win_cfg.use_diurnal_ctx)
    te_b = build_feature_bundle(X_te, t_te, static, window_mode=win_cfg.window_mode, use_diurnal_ctx=win_cfg.use_diurnal_ctx)
    full_norm = FeatureNormalizer().fit(full_tr_b, Y, times, anchor_halflife_days=win_cfg.anchor_halflife_days)
    te_t = full_norm.transform(te_b, half_inputs=True)

    test_preds: dict[str, np.ndarray] = {}
    bundle_models: list[dict[str, Any]] = []

    ridge_full = PerHourPhysicsRidge(alpha=45.0, halflife_days=win_cfg.recency_halflife_days).fit(full_tr_b, Y, times)
    test_preds["physics_ridge"] = ridge_full.predict(te_b)

    spec00_full = Specialist00ZRidge(alpha=25.0).fit(full_tr_b, Y)
    te_00_idx = np.flatnonzero(te_b["hours"] == 0)
    test_spec00 = spec00_full.predict(te_b, te_00_idx)

    analog_full = SubgridAnalogRefiner(k=6).fit(full_tr_b, Y, static, full_norm)
    test_analog = analog_full.predict_residual(te_b)

    xgb_boosters_json: list[str] = []
    if use_xgb:
        xm_full = XGBoostGPUDownscaler(
            max_rows=1_400_000, n_estimators=450, max_depth=8, lr=0.05, seed=42,
            device_str="cuda" if dev.type == "cuda" else "cpu",
        ).fit(full_tr_b, Y, times, full_norm, recency_halflife=win_cfg.recency_halflife_days)
        test_preds["xgb_gpu"] = xm_full.predict(te_b, full_norm)
        for v_i, bm in enumerate(xm_full.models):
            tmp_j = out_dir / f"_tmp_xgb_{v_i}.json"
            bm.save_model(str(tmp_j))
            xgb_boosters_json.append(tmp_j.read_text(encoding="utf-8"))
            tmp_j.unlink(missing_ok=True)

    full_seeds = (42,) if dry_run else (42, 101, 2026)
    for arch_name, w_arch, lr_mult in neural_specs:
        s_preds = []
        for sd in full_seeds:
            c_dict = asdict(win_cfg)
            c_dict.update(arch=arch_name, width=w_arch, lr=win_cfg.lr * lr_mult, seed=sd)
            cfg_s = TrainConfig(**c_dict)
            res = train_neural_fold(cfg_s, full_tr_b, Y, times, full_norm, device=dev)
            # Re-instantiate briefly for test inference
            m_eval = build_model(
                cfg_s, te_t["coarse"].shape[1], te_t["fine"].shape[1], te_t["synoptic"].shape[1],
                te_b["n_lags"], te_b["grid"], te_b["static_feats"],
            ).to(dev)
            m_eval.load_state_dict({k: (v.float() if v.dtype == torch.float16 else v) for k, v in res["state_fp16"].items()})
            s_preds.append(predict_neural(m_eval, te_t, full_norm.resid_sd, dev))
            del m_eval
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            bundle_models.append({"arch": arch_name, "width": w_arch, "depth": cfg_s.depth, "split_heads": cfg_s.split_heads, "seed": sd, "state_fp16": res["state_fp16"]})
        test_preds[arch_name] = np.mean(s_preds, axis=0).astype(np.float32)
        print(f"  [Full-Train] {arch_name:18s} ({len(full_seeds)} seeds) ready.", flush=True)

    # Blend test predictions with final regime weights
    te_m0 = te_b["hours"] == 0
    P_final = np.zeros((len(t_te), 70, 35, 4), dtype=np.float64)
    for mi, m in enumerate(model_names):
        P_final[~te_m0] += test_preds[m][~te_m0].astype(np.float64) * w_n0_final[mi][None, None, None, :]
        P_final[te_m0] += test_preds[m][te_m0].astype(np.float64) * w_00_final[mi][None, None, None, :]
    P_final[te_m0] += test_spec00.astype(np.float64) * w_00_final[-1][None, None, None, :]
    P_final[~te_m0] += test_analog[~te_m0].astype(np.float64) * analog_alpha_final[None, None, None, :]
    P_final[..., 0] = np.clip(P_final[..., 0], 0.0, 100.0)
    P_final = P_final.astype(np.float32)

    # Save portable <100 MB bundle
    bundle_path = out_dir / "modelo_colab_pro.pt"
    torch.save(
        {
            "arch": "KallpaCOER_AutoResearch_Ensemble",
            "recipe": asdict(win_cfg),
            "model_names": model_names,
            "neural_models": bundle_models,
            "normalizer": full_norm.state_dict(),
            "ridge_weights": {int(k): v.astype(np.float16) for k, v in ridge_full.weights.items()},
            "spec00_W": spec00_full.W.astype(np.float16),
            "analog_db": {"an": analog_full.an, "hrs": analog_full.hrs, "fine_resid": analog_full.fine_resid, "am": analog_full.am, "asd": analog_full.asd, "k": analog_full.k},
            "xgb_boosters_json": xgb_boosters_json,
            "w_n0": w_n0_final.astype(np.float32),
            "w_00": w_00_final.astype(np.float32),
            "analog_alpha": analog_alpha_final.astype(np.float32),
            "cv_summary": cv_summary,
        },
        bundle_path,
    )
    print(f"  Saved portable weights bundle: {bundle_path} ({bundle_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Generate & strictly verify Kaggle submission CSV
    if sample_sub_path.exists():
        sample = pd.read_csv(sample_sub_path)
        pos = {str(k): i for i, k in enumerate(t_te)}
        parts = sample["id"].str.split("_", expand=True)
        ti = parts[0].map(pos).values.astype(np.int64)
        rr = parts[1].astype(int).values
        cc = parts[2].astype(int).values
        sub = pd.DataFrame({"id": sample["id"]})
        for vi, vname in enumerate(VARS):
            vals = np.round(P_final[ti, rr, cc, vi], 4)
            assert np.isfinite(vals).all(), f"Non-finite predictions in {vname}!"
            sub[vname] = vals
        assert len(sub) == 646800, f"Expected 646800 rows, got {len(sub)}"
        sub_path = out_dir / "submission_colab_pro.csv"
        sub.to_csv(sub_path, index=False)
        print(f"  Verified Kaggle submission: {sub_path} ({len(sub):,} rows, {sub_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        for vname in VARS:
            print(f"    {vname}: min={sub[vname].min():.2f}, mean={sub[vname].mean():.2f}, max={sub[vname].max():.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="KallpaCOER AutoResearch Colab Pro Engine")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stage", choices=("autoresearch", "full", "all"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="Fast smoke test (2 epochs, 2 families)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_en, amp_dt, use_sc = get_amp_config(dev)
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"[AutoResearch] Device={gpu_name} | AMP={amp_en} ({amp_dt}, scaler={use_sc}) | XGBoost={HAS_XGB}", flush=True)

    tr = np.load(args.data_dir / "train.npz")
    te = np.load(args.data_dir / "test.npz")
    static = dict(np.load(args.data_dir / "static.npz"))
    X, Y, times = tr["X"], tr["Y"], tr["times"].astype(str)
    X_te, t_te = te["X"], te["times"].astype(str)

    if args.stage in ("autoresearch", "all"):
        win_cfg = run_autoresearch_loop(X, Y, times, static, args.out_dir, dev, dry_run=args.dry_run)
    else:
        rp = args.out_dir / "winning_recipe.json"
        win_cfg = TrainConfig(**json.loads(rp.read_text(encoding="utf-8"))) if rp.exists() else TrainConfig()

    if args.stage in ("full", "all"):
        run_full_ensemble_pipeline(
            win_cfg, X, Y, times, X_te, t_te, static,
            args.data_dir / "sample_submission.csv", args.out_dir, dev, dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
