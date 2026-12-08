"""
Fast, memory-lean GPU trainer with Same-Hour Meteorological Mixup, ModelEMA,
Cosine Warmup, and strictly leak-free 3-fold chronological validation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from train.kallpacoer_v3.features import FeatureNormalizer, build_feature_bundle, times_to_epoch_hours
from train.kallpacoer_v3.models import (
    AndesConvNeXtUNet,
    AndesCrossAttnUNet,
    AndesDilatedContextFiLM,
    AndesTFNOHybrid,
    AndesUNetFiLMv3,
)
from train.kallpacoer_v3.optim_tools import (
    ModelEMA,
    OfficialSkillLoss,
    evaluate_official,
    make_cosine_warmup_scheduler,
)

CHRONO_FOLDS = (
    ("may_late", "2024051600", "2024053100"),
    ("jun_01_15", "2024060100", "2024061600"),
    ("jun_16_30", "2024061600", "2024070100"),
)


@dataclass
class TrainConfig:
    arch: str = "unet_film"
    width: int = 48
    depth: int = 4
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1.8e-3
    weight_decay: float = 2.5e-2
    drop_path: float = 0.10
    spatial_drop: float = 0.08
    ema_decay: float = 0.990
    noise_std: float = 0.05
    mixup_prob: float = 0.50
    mixup_alpha: float = 0.40
    grad_weight: float = 0.0
    var_boost: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    recency_halflife_days: float = 0.0
    hour3_boost: float = 1.0
    seed: int = 42
    window_mode: str = "bidir5"
    use_bf16: bool = True


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig, coarse_ch: int, fine_ch: int, syn_dim: int, grid_np: np.ndarray, static_np: np.ndarray) -> nn.Module:
    if cfg.arch == "unet_film":
        return AndesUNetFiLMv3(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop)
    if cfg.arch == "convnext_unet":
        return AndesConvNeXtUNet(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop)
    if cfg.arch == "tfno_hybrid":
        return AndesTFNOHybrid(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, depth=cfg.depth, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop)
    if cfg.arch == "cross_attn_unet":
        return AndesCrossAttnUNet(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop)
    if cfg.arch == "dilated_context":
        return AndesDilatedContextFiLM(coarse_ch, fine_ch, syn_dim, grid_np, static_np, width=cfg.width, drop_path=cfg.drop_path, spatial_drop=cfg.spatial_drop)
    raise ValueError(f"Unknown arch: {cfg.arch}")


def compute_sample_weights(times_str: np.ndarray, cfg: TrainConfig) -> np.ndarray:
    N = len(times_str)
    w = np.ones(N, dtype=np.float32)
    if cfg.recency_halflife_days > 0.0:
        ep_h = times_to_epoch_hours(times_str)
        age_days = (ep_h.max() - ep_h).astype(np.float32) / 24.0
        w *= (2.0 ** (-age_days / cfg.recency_halflife_days)).astype(np.float32)
    if cfg.hour3_boost != 1.0:
        hrs = np.array([int(s[-2:]) for s in times_str], dtype=np.int64)
        w *= np.where((hrs % 3) == 0, cfg.hour3_boost, 1.0).astype(np.float32)
    w /= w.mean()
    return w


@torch.no_grad()
def predict_neural(
    model: nn.Module,
    data_t: dict[str, np.ndarray],
    resid_sd: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> np.ndarray:
    model.eval()
    N = len(data_t["hours"])
    rsd = torch.tensor(resid_sd, dtype=torch.float32, device=device)
    out = []
    amp_enabled = use_bf16 and device.type == "cuda"
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        c = torch.from_numpy(data_t["coarse"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
        f = torch.from_numpy(data_t["fine"][s:e]).to(device, dtype=torch.float32, non_blocking=True)
        syn = torch.from_numpy(data_t["synoptic"][s:e]).to(device, non_blocking=True)
        ag = torch.from_numpy(data_t["anchor_gfs"][s:e]).to(device, non_blocking=True)
        cl = torch.from_numpy(data_t["clim_h"][s:e]).to(device, non_blocking=True)
        hr = torch.from_numpy(data_t["hours"][s:e]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            pred = model(c, f, syn, ag, cl, rsd, hr)
        p = pred.float().cpu().numpy()
        p[..., 0] = np.clip(p[..., 0], 0.0, 100.0)
        out.append(p)
    return np.concatenate(out, axis=0).astype(np.float32)


def train_neural_fold(
    cfg: TrainConfig,
    tr_bundle: dict[str, np.ndarray],
    Y_tr: np.ndarray,
    t_tr: np.ndarray,
    norm: FeatureNormalizer,
    va_bundle: dict[str, np.ndarray] | None = None,
    Y_va: np.ndarray | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    tr_t = norm.transform(tr_bundle, half_inputs=True)
    va_t = norm.transform(va_bundle, half_inputs=True) if va_bundle is not None else None

    coarse_ch = tr_t["coarse"].shape[1]
    fine_ch = tr_t["fine"].shape[1]
    syn_dim = tr_t["synoptic"].shape[1]
    model = build_model(cfg, coarse_ch, fine_ch, syn_dim, tr_bundle["grid"], tr_bundle["static_feats"]).to(dev)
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

    # Same-hour index lookup for physically exact Same-Hour Meteorological Mixup!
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

    amp_enabled = cfg.use_bf16 and dev.type == "cuda"
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    best_score = -1e9
    best_epoch = cfg.epochs
    best_state = None
    best_pred = None
    best_metrics = None

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        ep_loss = 0.0
        n_b = 0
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

            # Same-Hour Meteorological Mixup: blends two distinct days at the EXACT same UTC hour!
            if cfg.mixup_prob > 0.0 and rng.random() < cfg.mixup_prob:
                b_hrs = hrs_np[b_np]
                partner_np = np.array([by_hour[h][rng.integers(len(by_hour[h]))] for h in b_hrs], dtype=np.int64)
                p_idx = torch.from_numpy(partner_np).to(dev)
                lam = float(rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                cb = lam * cb + (1.0 - lam) * c_gpu[p_idx].float()
                fb = lam * fb + (1.0 - lam) * f_gpu[p_idx].float()
                sb = lam * sb + (1.0 - lam) * s_gpu[p_idx]
                agb = lam * agb + (1.0 - lam) * ag_gpu[p_idx]
                # clb is identical for same-hour partners!
                yb = lam * yb + (1.0 - lam) * y_gpu[p_idx]
                if wb is not None:
                    wb = lam * wb + (1.0 - lam) * sw_gpu[p_idx]

            if cfg.noise_std > 0.0:
                cb = cb + torch.randn_like(cb) * cfg.noise_std
                fb = fb + torch.randn_like(fb) * cfg.noise_std

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                pred = model(cb, fb, sb, agb, clb, rsd_gpu, hb)
                loss = criterion(pred, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            ema.update(model)
            ep_loss += float(loss.item())
            n_b += 1

        if va_t is not None and Y_va is not None and (ep % 5 == 0 or ep == cfg.epochs):
            pred_va = predict_neural(ema.module, va_t, norm.resid_sd, dev, use_bf16=cfg.use_bf16)
            m = evaluate_official(pred_va, Y_va, va_t["hours"])
            if m["skill_3h"] > best_score:
                best_score = m["skill_3h"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
                best_pred = pred_va
                best_metrics = m
            if verbose:
                print(
                    f"    [{cfg.arch}] ep {ep:02d}/{cfg.epochs} loss={ep_loss/n_b:.4f} "
                    f"val3h={m['skill_3h']:.5f} (best={best_score:.5f}@{best_epoch}) rmse={m['rmse_3h']}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    final_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
    final_pred = None
    final_metrics = None
    if va_t is not None and Y_va is not None:
        final_pred = predict_neural(ema.module, va_t, norm.resid_sd, dev, use_bf16=cfg.use_bf16)
        final_metrics = evaluate_official(final_pred, Y_va, va_t["hours"])

    del c_gpu, f_gpu, s_gpu, ag_gpu, cl_gpu, h_gpu, y_gpu, model, ema, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arch": cfg.arch,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "best_pred": best_pred,
        "best_state": best_state,
        "final_metrics": final_metrics,
        "final_pred": final_pred,
        "final_state": final_state,
        "elapsed_s": round(elapsed, 2),
    }


def prepare_fold_bundles(
    X: np.ndarray,
    Y: np.ndarray,
    times_str: np.ndarray,
    static: dict[str, np.ndarray],
    start: str,
    stop: str,
    window_mode: str = "bidir5",
    anchor_halflife_days: float = 0.0,
) -> dict[str, Any]:
    """Strictly leak-free split: feature bundles built independently on train and val."""
    tr_idx = np.flatnonzero(times_str < start)
    va_idx = np.flatnonzero((times_str >= start) & (times_str < stop))
    tr_bundle = build_feature_bundle(X[tr_idx], times_str[tr_idx], static, window_mode=window_mode)
    va_bundle = build_feature_bundle(X[va_idx], times_str[va_idx], static, window_mode=window_mode)
    Y_tr, t_tr = Y[tr_idx], times_str[tr_idx]
    Y_va, t_va = Y[va_idx], times_str[va_idx]
    norm = FeatureNormalizer().fit(
        tr_bundle, Y_tr, np.arange(len(tr_idx)), times_str=t_tr, anchor_halflife_days=anchor_halflife_days
    )
    return {
        "tr_bundle": tr_bundle,
        "va_bundle": va_bundle,
        "Y_tr": Y_tr,
        "t_tr": t_tr,
        "Y_va": Y_va,
        "t_va": t_va,
        "norm": norm,
    }
