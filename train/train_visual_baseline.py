"""
Entrenamiento rápido y reproducible del modelo neuronal base `AndesResUNetFiLM`
para dejar `models/modelo.pt` operando de punta a punta en el producto visual KallpaCOER 3D
mientras el equipo itera hacia el score final en Kaggle.

Usa EXCLUSIVAMENTE la data oficial de la competencia (`data/train.npz` y `data/static.npz`)
con validación temporal estricta (últimas 2 semanas de junio, horas 00..21 cada 3 h).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.model_adapter import (
    AndesResUNetFiLM,
    build_dem_features,
    build_sampling_grid,
    interpolate_gfs_to_wrf,
)

SEED = 42
EPOCHS = 32
BATCH_SIZE = 32
WIDTH = 64
VARS = ["RH", "T", "U", "V"]


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_windows(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    ts = pd.to_datetime(t, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), 3) + X.shape[1:], dtype=np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate([2, 1, 0]):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def compute_climatology(Y: np.ndarray, hours: np.ndarray) -> np.ndarray:
    return np.stack([Y[hours == h].mean(axis=0) for h in range(24)], axis=0).astype(np.float32)


def main() -> None:
    seed_everything(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[IAlaMichi] Entrenando AndesResUNetFiLM (width={WIDTH}, epochs={EPOCHS}) en {dev}...")

    tr = np.load(ROOT / "data" / "train.npz")
    st = dict(np.load(ROOT / "data" / "static.npz"))
    Xtr, Ytr, ttr = tr["X"], tr["Y"], tr["times"].astype(str)
    hours = np.array([int(s[-2:]) for s in ttr], dtype=np.int64)

    # Corte temporal estricto (últimas 2 semanas de junio, igual al starter)
    val_mask = ttr >= "2024061600"
    trn_mask = ~val_mask
    # Subconjunto evaluado en Kaggle (cada 3 horas: 00, 03, ..., 21 UTC)
    val_3h_mask = val_mask & ((hours % 3) == 0)

    print("  Construyendo ventanas 3h e interpolación bilineal GFS...")
    Wtr = build_windows(Xtr, ttr)
    Xg_all = interpolate_gfs_to_wrf(Xtr, st)

    mu_x = Xtr[trn_mask].mean(axis=(0, 1, 2), keepdims=True).astype(np.float32)
    sd_x = (Xtr[trn_mask].std(axis=(0, 1, 2), keepdims=True) + 1e-6).astype(np.float32)
    clim_trn = compute_climatology(Ytr[trn_mask], hours[trn_mask])
    anom_sd = (Ytr[trn_mask] - clim_trn[hours[trn_mask]]).std(axis=(0, 1, 2)).astype(np.float32)

    # Denominadores RMSE de climatología en validación (todas las horas y cada 3h)
    clim_rmse_val = np.sqrt(((clim_trn[hours[val_mask]] - Ytr[val_mask]) ** 2).mean(axis=(0, 1, 2)))
    clim_rmse_val3 = np.sqrt(((clim_trn[hours[val_3h_mask]] - Ytr[val_3h_mask]) ** 2).mean(axis=(0, 1, 2)))
    print(f"  Climatología RMSE val (24h): {np.round(clim_rmse_val, 3)} | (3h): {np.round(clim_rmse_val3, 3)}")

    W_norm = ((Wtr - mu_x[:, None]) / sd_x[:, None]).astype(np.float32)
    Xg_norm = ((Xg_all - mu_x) / sd_x).astype(np.float32)

    grid_np = build_sampling_grid(st)
    dem_feats_np = build_dem_features(st)
    model = AndesResUNetFiLM(grid_np, dem_feats_np, width=WIDTH).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros del modelo: {n_params:,}")

    CLIM = torch.tensor(clim_trn, dtype=torch.float32, device=dev)
    ASD = torch.tensor(anom_sd, dtype=torch.float32, device=dev)
    # Pesos de pérdida alineados con la escala Skill Score (RMSE_clim de train->val)
    LOSS_SCALE = torch.tensor(clim_rmse_val, dtype=torch.float32, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2e-4)
    itr = np.where(trn_mask)[0]
    steps_per_ep = int(np.ceil(len(itr) / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, total_steps=EPOCHS * steps_per_ep)

    def eval_subset(mask: np.ndarray, denom: np.ndarray):
        model.eval()
        idx = np.where(mask)[0]
        preds = []
        with torch.no_grad():
            for s in range(0, len(idx), 64):
                b = idx[s : s + 64]
                xb = torch.tensor(W_norm[b], device=dev)
                xir = torch.tensor(Xg_all[b], device=dev)
                xin = torch.tensor(Xg_norm[b], device=dev)
                hb = torch.tensor(hours[b], device=dev)
                preds.append(model(xb, xir, xin, CLIM[hb], ASD, hb).cpu().numpy())
        P = np.concatenate(preds, axis=0)
        rmse = np.sqrt(((P - Ytr[mask]) ** 2).mean(axis=(0, 1, 2)))
        score = float(1.0 - (rmse / denom).mean())
        return score, dict(zip(VARS, [round(float(x), 3) for x in rmse]))

    best_score = -9e9
    best_state = None
    best_rmse = None

    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        np.random.shuffle(itr)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, len(itr), BATCH_SIZE):
            b = itr[s : s + BATCH_SIZE]
            xb = torch.tensor(W_norm[b], device=dev)
            xir = torch.tensor(Xg_all[b], device=dev)
            xin = torch.tensor(Xg_norm[b], device=dev)
            hb = torch.tensor(hours[b], device=dev)
            yb = torch.tensor(Ytr[b], device=dev)

            pred = model(xb, xir, xin, CLIM[hb], ASD, hb)
            # Pérdida RMSE normalizada directamente alineada con la métrica Skill Score
            mse_v = ((pred - yb) ** 2).mean(dim=(0, 1, 2))
            loss_skill = (torch.sqrt(mse_v + 1e-6) / LOSS_SCALE).mean()
            # Regularización suave de consistencia espacial en T, U, V
            gx_p = pred[:, :, 1:, 1:] - pred[:, :, :-1, 1:]
            gx_y = yb[:, :, 1:, 1:] - yb[:, :, :-1, 1:]
            gy_p = pred[:, 1:, :, 1:] - pred[:, :-1, :, 1:]
            gy_y = yb[:, 1:, :, 1:] - yb[:, :-1, :, 1:]
            loss_grad = (F.l1_loss(gx_p, gx_y) + F.l1_loss(gy_p, gy_y)) * 0.03
            loss = loss_skill + loss_grad

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        sc_all, rmse_all = eval_subset(val_mask, clim_rmse_val)
        sc_3h, _ = eval_subset(val_3h_mask, clim_rmse_val3)
        if sc_all > best_score:
            best_score = sc_all
            best_rmse = rmse_all
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 4 == 0 or ep == 0 or ep == EPOCHS - 1:
            print(
                f"  época {ep+1:02d}/{EPOCHS} · loss {ep_loss/n_b:.4f} · "
                f"val24 {sc_all:.4f} · val3h {sc_3h:.4f} · {rmse_all} · {time.time()-t0:.1f}s"
            )

    print(f"\n[IAlaMichi] Mejor score validación (Jun 16-30): {best_score:.4f} | RMSE: {best_rmse}")

    # Guardar bundle limpio (solo state_dict + stats de inferencia, sin estado del optimizador)
    os.makedirs(ROOT / "models", exist_ok=True)
    out_path = ROOT / "models" / "modelo.pt"
    bundle = {
        "arch": "AndesResUNetFiLM",
        "width": WIDTH,
        "state_dict": best_state,
        "mu_x": mu_x,
        "sd_x": sd_x,
        "clim_all": clim_trn,
        "anom_sd": anom_sd,
        "meta": {
            "architecture": "AndesResUNetFiLM (Baseline Neuronal 00-UTC FiLM)",
            "val_score": round(best_score, 4),
            "val_rmse": best_rmse,
            "seed": SEED,
            "epochs": EPOCHS,
        },
    }
    torch.save(bundle, out_path)
    print(f"[IAlaMichi] Pesos guardados en {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
