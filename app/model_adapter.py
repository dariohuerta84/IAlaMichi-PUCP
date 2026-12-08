"""
Adaptador Plug-and-Play del Modelo Neuronal de Downscaling (KallpaCOER 3D).

Conecta la salida en vivo/histórica de `app/gfs_forecast.py` (GFS ~27 km)
con los pesos oficiales entrenados por el equipo en `models/modelo.pt`
para generar mapas de alta resolución (3 km, 70x35x4: RH, T, U, V).

Cómo conectar el modelo final entrenado por tu compañero:
  Opción A (Automática — recomendada):
    Guardar un diccionario checkpoint en `models/modelo.pt` con:
      {"arch": "AndesResUNetFiLM", "state_dict": ..., "mu_x": ..., "sd_x": ...,
       "clim_all": ..., "anom_sd": ..., "meta": {...}}
  Opción B (Modelo personalizado de Kaggle):
    Crear `models/custom_model.py` con dos funciones:
      load_model(weights_path, static, device) -> obj
      predict(model_obj, X_gfs, times, static, device) -> np.ndarray (H, 70, 35, 4)
    Este adaptador lo detecta y carga automáticamente con prioridad #1.
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast, make_windows

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def find_static_path() -> Path:
    candidates = [
        DATA_DIR / "static.npz",
        ROOT / "hackathon-ia-pucp-2026" / "static.npz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No se encontró static.npz en data/static.npz. "
        "Descarga la data de Kaggle (hackathon-ia-pucp-2026) dentro de data/."
    )


def load_static() -> dict[str, np.ndarray]:
    return dict(np.load(find_static_path()))


def interpolate_gfs_to_wrf(X: np.ndarray, static: dict[str, np.ndarray]) -> np.ndarray:
    """Interpolación bilineal exacta por coordenadas: (H, 17, 13, 4) GFS -> (H, 70, 35, 4) WRF (fila 0 = sur)."""
    wrf_lats = static["wrf_lats"]
    wrf_lons = static["wrf_lons"]
    lat_g = GFS_LATS[::-1]  # sur -> norte (creciente)
    Xs = X[:, ::-1]
    fi = np.interp(wrf_lats, lat_g, np.arange(len(lat_g)))
    fj = np.interp(wrf_lons, GFS_LONS, np.arange(len(GFS_LONS)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(GFS_LONS) - 2)
    di = (fi - i0)[None, :, None, None]
    dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]
    B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]
    D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1.0 - dj) + B * dj) * (1.0 - di) + (C * (1.0 - dj) + D * dj) * di).astype(np.float32)


def build_dem_features(static: dict[str, np.ndarray]) -> np.ndarray:
    """
    Derivadas físicas del relieve oficial DEM (70, 35) -> (8, 70, 35):
      0: DEM z-score
      1: Anomalía sub-grilla DEM - DEM_suavizado_9x9
      2: dz/dx (pendiente zonal)
      3: dz/dy (pendiente meridional)
      4: Magnitud de pendiente
      5: Laplaciano / curvatura (valles vs cumbres)
      6: Latitud normalizada
      7: Longitud normalizada
    """
    dem = static["dem"].astype(np.float32)
    dem_z = (dem - dem.mean()) / (dem.std() + 1e-6)

    # Suavizado 9x9 (~27 km equivalente GFS)
    pad = 4
    dp = np.pad(dem, pad, mode="edge")
    smooth = np.zeros_like(dem)
    for di in range(9):
        for dj in range(9):
            smooth += dp[di : di + dem.shape[0], dj : dj + dem.shape[1]]
    smooth /= 81.0
    anom = (dem - smooth) / 500.0

    dz_dy, dz_dx = np.gradient(dem / 1000.0)
    slope = np.sqrt(dz_dx ** 2 + dz_dy ** 2)
    d2y = np.gradient(dz_dy, axis=0)
    d2x = np.gradient(dz_dx, axis=1)
    lap = d2x + d2y

    wlat = static["wrf_lats"].astype(np.float32)
    wlon = static["wrf_lons"].astype(np.float32)
    lat_n = ((wlat - wlat.mean()) / (wlat.std() + 1e-6))[:, None] * np.ones((1, dem.shape[1]), np.float32)
    lon_n = np.ones((dem.shape[0], 1), np.float32) * ((wlon - wlon.mean()) / (wlon.std() + 1e-6))[None, :]

    return np.stack([dem_z, anom, dz_dx, dz_dy, slope, lap, lat_n, lon_n], axis=0).astype(np.float32)


def build_sampling_grid(static: dict[str, np.ndarray]) -> np.ndarray:
    glat, glon = static["gfs_lats"], static["gfs_lons"]
    wlat, wlon = static["wrf_lats"], static["wrf_lons"]
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1)[None].astype(np.float32)


class ResBlockFiLM(nn.Module):
    """Bloque residual 2D con GroupNorm, SiLU y modulación FiLM condicionada por la hora UTC."""

    def __init__(self, ch: int, cond_dim: int):
        super().__init__()
        groups = 8 if ch % 8 == 0 else 4
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(groups, ch)
        self.film = nn.Linear(cond_dim, ch * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma[..., None, None]) + beta[..., None, None]
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class AndesResUNetFiLM(nn.Module):
    """
    Arquitectura compacta y físicamente condicionada para downscaling GFS (17x13) -> WRF (70x35):
    - Embedding discreto de 24 horas UTC + sin/cos + bandera `is_00utc` (captura spin-up 00 UTC).
    - Contexto sinóptico del dominio (media de GFS en el timestep) para generalizar estación húmeda -> seca.
    - Encoder GFS -> grid_sample -> fusión con 8 canales DEM + GFS bilineal + climatología -> ResU-Net 2 escalas.
    - Cabeza residual de doble anclaje por hora UTC (mezcla aprendida de climatología y GFS + residual neuronal).
    """

    def __init__(self, grid_np: np.ndarray, dem_feats_np: np.ndarray, width: int = 64):
        super().__init__()
        self.register_buffer("grid", torch.tensor(grid_np, dtype=torch.float32))
        self.register_buffer("dem_feats", torch.tensor(dem_feats_np[None], dtype=torch.float32))

        cond_dim = 32
        self.hour_emb = nn.Embedding(24, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(16 + 3 + 4, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Encoder GFS: ventana 3h (12) + tendencias dX (4) + sin/cos hora (2) = 18 canales
        self.enc_in = nn.Conv2d(18, width, 3, padding=1)
        self.enc_b1 = ResBlockFiLM(width, cond_dim)
        self.enc_b2 = ResBlockFiLM(width, cond_dim)

        # Mapa espacial estático compacto y regularizado
        self.static_lat = nn.Parameter(torch.zeros(1, 6, 70, 35))

        # Decoder ResU-Net multiescala: width + 8 (DEM) + 4 (GFS interp norm) + 6 (static)
        in_dec = width + 8 + 4 + 6
        self.dec_in = nn.Conv2d(in_dec, width, 3, padding=1)
        self.d1 = ResBlockFiLM(width, cond_dim)

        self.down = nn.Conv2d(width, width, 3, stride=2, padding=1)  # 35x18
        self.mid1 = ResBlockFiLM(width, cond_dim)
        self.mid2 = ResBlockFiLM(width, cond_dim)

        self.up_fuse = nn.Conv2d(width * 2, width, 3, padding=1)
        self.d2 = ResBlockFiLM(width, cond_dim)
        self.out_head = nn.Conv2d(width, 4, 1)

        # Puerta aprendida por hora UTC (24, 4) para mezclar GFS interp vs climatología (vital en 00 UTC)
        self.hour_gfs_gate = nn.Parameter(torch.zeros(24, 4))

    def forward(
        self,
        x_win: torch.Tensor,
        x_interp_raw: torch.Tensor,
        x_interp_norm: torch.Tensor,
        clim_h: torch.Tensor,
        anom_sd: torch.Tensor,
        hour_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        x_win: (B, 3, 17, 13, 4) normalizado
        x_interp_raw: (B, 70, 35, 4) en unidades físicas
        x_interp_norm: (B, 70, 35, 4) normalizado
        clim_h: (B, 70, 35, 4) climatología de la hora h en unidades físicas
        anom_sd: (4,) desviación estándar de anomalías
        hour_idx: (B,) enteros 0..23
        """
        B = x_win.shape[0]
        h_float = hour_idx.float()
        ang = 2.0 * np.pi * h_float / 24.0
        sin_h = torch.sin(ang)
        cos_h = torch.cos(ang)
        is_00 = (hour_idx == 0).float()

        # Media espacial del GFS actual t (contexto sinóptico)
        synoptic = x_win[:, -1].mean(dim=(1, 2))  # (B, 4)
        cond_in = torch.cat(
            [self.hour_emb(hour_idx), sin_h[:, None], cos_h[:, None], is_00[:, None], synoptic], dim=-1
        )
        cond = self.cond_mlp(cond_in)

        # Tendencia reciente X_t - X_{t-1}
        dx = x_win[:, -1] - x_win[:, -2]  # (B, 17, 13, 4)
        x_cat = torch.cat([x_win.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13), dx.permute(0, 3, 1, 2)], dim=1)
        hh = torch.stack([sin_h, cos_h], dim=1)[..., None, None].expand(B, 2, 17, 13)
        f = F.silu(self.enc_in(torch.cat([x_cat, hh], dim=1)))
        f = self.enc_b1(f, cond)
        f = self.enc_b2(f, cond)

        # Proyección exacta de grilla GFS -> grilla WRF (70x35)
        f_wrf = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        xin = x_interp_norm.permute(0, 3, 1, 2)
        h0 = F.silu(
            self.dec_in(
                torch.cat(
                    [
                        f_wrf,
                        self.dem_feats.expand(B, -1, -1, -1),
                        xin,
                        self.static_lat.expand(B, -1, -1, -1),
                    ],
                    dim=1,
                )
            )
        )
        s1 = self.d1(h0, cond)
        m = self.mid2(self.mid1(F.silu(self.down(s1)), cond), cond)
        m_up = F.interpolate(m, size=(70, 35), mode="bilinear", align_corners=False)
        u = F.silu(self.up_fuse(torch.cat([s1, m_up], dim=1)))
        u = self.d2(u, cond)
        delta_norm = self.out_head(u).permute(0, 2, 3, 1)  # (B, 70, 35, 4)

        alpha = torch.sigmoid(self.hour_gfs_gate[hour_idx])[:, None, None, :]  # (B, 1, 1, 4)
        base = (1.0 - alpha) * clim_h + alpha * x_interp_raw
        pred = base + delta_norm * anom_sd[None, None, None, :]
        # Clamping físico suave para RH en inferencia
        rh_clamped = torch.clamp(pred[..., 0:1], 0.0, 100.0)
        return torch.cat([rh_clamped, pred[..., 1:]], dim=-1)


class ModelService:
    """Gestor único de carga de pesos `models/modelo.pt` e inferencia + caché Open-Meteo."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.static = load_static()
        self.custom_module = None
        self.custom_obj = None
        self.bundle: dict[str, Any] | None = None
        self.model: nn.Module | None = None
        self.meta: dict[str, Any] = {}
        self._load_active_model()

    def _load_active_model(self) -> None:
        weights_path = MODELS_DIR / "modelo.pt"
        custom_py = MODELS_DIR / "custom_model.py"

        # Prioridad 1: Módulo personalizado del compañero (si existe `models/custom_model.py`)
        if custom_py.exists() and weights_path.exists():
            spec = importlib.util.spec_from_file_location("custom_model", custom_py)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.custom_module = mod
                self.custom_obj = mod.load_model(str(weights_path), self.static, self.device)
                size_mb = weights_path.stat().st_size / 1e6
                self.meta = {
                    "source": "models/custom_model.py + models/modelo.pt",
                    "architecture": getattr(mod, "ARCH_NAME", "Modelo Final IAlaMichi"),
                    "weights_mb": round(size_mb, 2),
                    "device": str(self.device),
                    "is_neural": True,
                }
                return

        # Prioridad 2: Checkpoint estándar `models/modelo.pt` (AndesResUNetFiLM)
        if weights_path.exists():
            ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and ckpt.get("arch") == "AndesResUNetFiLM":
                grid_np = build_sampling_grid(self.static)
                dem_feats_np = build_dem_features(self.static)
                width = int(ckpt.get("width", 64))
                net = AndesResUNetFiLM(grid_np, dem_feats_np, width=width).to(self.device)
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                self.model = net
                self.bundle = ckpt
                n_params = sum(p.numel() for p in net.parameters())
                size_mb = weights_path.stat().st_size / 1e6
                self.meta = {
                    "source": "models/modelo.pt",
                    "architecture": ckpt.get("meta", {}).get("architecture", "AndesResUNetFiLM (Baseline Neuronal)"),
                    "params": n_params,
                    "weights_mb": round(size_mb, 2),
                    "val_score": ckpt.get("meta", {}).get("val_score"),
                    "val_rmse": ckpt.get("meta", {}).get("val_rmse"),
                    "device": str(self.device),
                    "is_neural": True,
                }
                return

        # Respaldo determinista físico solo si aún no existe `models/modelo.pt`
        self.meta = {
            "source": "fallback_fisico_sin_pesos",
            "architecture": "Respaldo Físico Lapse-Rate (colocar models/modelo.pt)",
            "weights_mb": 0.0,
            "device": "cpu",
            "is_neural": False,
        }

    def predict(self, X_gfs: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Ejecuta inferencia sobre X_gfs (H, 17, 13, 4) y devuelve:
          (Y_model (H, 70, 35, 4), Y_gfs_bilinear (H, 70, 35, 4), elapsed_ms)
        """
        t0 = time.perf_counter()
        Y_gfs = interpolate_gfs_to_wrf(X_gfs, self.static)

        if self.custom_module is not None:
            Y_mod = self.custom_module.predict(self.custom_obj, X_gfs, times, self.static, self.device)
            return Y_mod.astype(np.float32), Y_gfs, (time.perf_counter() - t0) * 1000.0

        if self.model is not None and self.bundle is not None:
            Xw, _ = make_windows(X_gfs, times, k=3)
            mu_x = np.asarray(self.bundle["mu_x"], dtype=np.float32)
            sd_x = np.asarray(self.bundle["sd_x"], dtype=np.float32)
            clim_all = torch.tensor(self.bundle["clim_all"], dtype=torch.float32, device=self.device)
            anom_sd = torch.tensor(self.bundle["anom_sd"], dtype=torch.float32, device=self.device)

            hours = np.array([int(str(s)[-2:]) for s in times], dtype=np.int64)
            Xw_norm = (Xw - mu_x) / sd_x
            Y_gfs_norm = (Y_gfs - mu_x[0, 0, 0]) / sd_x[0, 0, 0]

            preds = []
            bs = 32
            with torch.no_grad():
                for s in range(0, len(Xw), bs):
                    e = min(s + bs, len(Xw))
                    xb = torch.tensor(Xw_norm[s:e], dtype=torch.float32, device=self.device)
                    xir = torch.tensor(Y_gfs[s:e], dtype=torch.float32, device=self.device)
                    xin = torch.tensor(Y_gfs_norm[s:e], dtype=torch.float32, device=self.device)
                    hb = torch.tensor(hours[s:e], dtype=torch.long, device=self.device)
                    out = self.model(xb, xir, xin, clim_all[hb], anom_sd, hb)
                    preds.append(out.cpu().numpy())
            Y_mod = np.concatenate(preds, axis=0).astype(np.float32)
            return Y_mod, Y_gfs, (time.perf_counter() - t0) * 1000.0

        # Respaldo lapse-rate si todavía no se ha entrenado `models/modelo.pt`
        dem = self.static["dem"]
        pad = 4
        dp = np.pad(dem, pad, mode="edge")
        dem_smooth = sum(
            dp[i : i + dem.shape[0], j : j + dem.shape[1]] for i in range(9) for j in range(9)
        ) / 81.0
        Y_mod = Y_gfs.copy()
        Y_mod[..., 1] -= 0.0045 * (dem - dem_smooth)[None]
        return Y_mod, Y_gfs, (time.perf_counter() - t0) * 1000.0

    def fetch_gfs(
        self,
        mode: str = "live",
        hours: int = 48,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """
        Obtiene GFS desde Open-Meteo usando `gfs_forecast.py` con caché obligatoria y respaldo offline.
        """
        if mode == "historical":
            sd = start_date or "2024-06-24"
            ed = end_date or "2024-06-25"
            cache_file = APP_DIR / f"gfs_hist_cache_{sd}_{ed}.npz"
            if cache_file.exists():
                d = np.load(cache_file)
                return d["X"], d["times"].astype(str), f"Histórico GFS ({sd} a {ed} · caché local)"
            try:
                X, times = get_gfs_forecast(start_date=sd, end_date=ed)
                np.savez_compressed(cache_file, X=X, times=times)
                return X, times.astype(str), f"Histórico Open-Meteo GFS ({sd} a {ed})"
            except Exception as exc:
                # Si Open-Meteo da límite 429 y el rango está en train/test local, respalda sin romper demo
                local_tr = DATA_DIR / "train.npz"
                if local_tr.exists():
                    tr = np.load(local_tr)
                    t_all = tr["times"].astype(str)
                    s_key = sd.replace("-", "") + "00"
                    e_key = ed.replace("-", "") + "23"
                    mask = (t_all >= s_key) & (t_all <= e_key)
                    if mask.sum() >= 12:
                        return tr["X"][mask], t_all[mask], f"Histórico GFS respaldado ({sd} a {ed})"
                raise RuntimeError(f"No se pudo descargar histórico Open-Meteo: {exc}") from exc

        # Modo En Vivo (pronóstico actual Open-Meteo GFS)
        cache_live = APP_DIR / "gfs_cache.npz"
        try:
            X, times = get_gfs_forecast(
                forecast_hours=hours,
                past_hours=2,
                cache_path=str(cache_live),
                cache_max_age_h=3.0,
            )
            # Recorta a las próximas `hours` horas si past_hours añadió 2 horas extra al inicio
            if len(times) > hours:
                X = X[-hours:]
                times = times[-hours:]
            return X, times.astype(str), f"Open-Meteo GFS en vivo (+{len(times)} h · caché 3 h)"
        except Exception as exc:
            if cache_live.exists():
                d = np.load(cache_live)
                return d["X"][-hours:], d["times"].astype(str)[-hours:], "Open-Meteo GFS (respaldo caché local)"
            raise RuntimeError(f"Error consultando Open-Meteo GFS: {exc}") from exc
