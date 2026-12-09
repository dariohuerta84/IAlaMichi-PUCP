#!/usr/bin/env python3
"""
Generador reproducible de activos visuales 3D y SVG animados para README.md de KallpaCOER 3D.

Usa los datos reales del proyecto (data/static.npz, models/modelo.pt y episodio 24–25 Jun 2024)
para producir en docs/assets/:
  1. hero_cordillera_3d.svg            (1200x360) Cabecera editorial arquitectónica animada + 4 integrantes
  2. downscaling_pipeline_animated.svg (1200x255) Flujo animado GFS 17x13 -> AndesResUNetFiLM -> 70x35 -> COER
  3. cordillera_3d_turntable.gif       (900x460)  Órbita 3D real morphing Biomas -> GFS 27km -> IFIA -> IHA
  4. gfs_vs_3km_compare.gif            (960x440)  Comparativa 3D animada hora a hora (24–25 Jun 2024)
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.model_adapter import ModelService
from app.physics_engine import build_operational_payload


def _bilinear_resize(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape
    ys = np.linspace(0, in_h - 1, out_h)
    xs = np.linspace(0, in_w - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = arr[y0[:, None], x0[None, :]] * (1 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return top * (1 - wy) + bot * wy


def _blockify_gfs(grid: np.ndarray, block: int = 9) -> np.ndarray:
    h, w = grid.shape
    out = np.zeros_like(grid, dtype=np.float32)
    for r in range(0, h, block):
        for c in range(0, w, block):
            sub = grid[r : min(h, r + block), c : min(w, c + block)]
            out[r : min(h, r + block), c : min(w, c + block)] = float(np.mean(sub))
    return out


def _biome_rgb(dem: np.ndarray) -> np.ndarray:
    """Coloreado natural por piso altitudinal: queñuales en valles (<3,600m) y nieve (>4,200m)."""
    h, w = dem.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    gy, gx = np.gradient(dem)
    slope = np.clip(np.hypot(gx, gy) / 480.0, 0.0, 1.0)

    # Normalización por pisos altitudinales
    t_valley = np.clip((dem - 1200.0) / 2100.0, 0.0, 1.0)
    t_puna = np.clip((dem - 3100.0) / 950.0, 0.0, 1.0)
    t_snow = np.clip((dem - 4180.0 - slope * 380.0) / 520.0, 0.0, 1.0)
    t_glacier = np.clip((dem - 4750.0) / 600.0, 0.0, 1.0)

    c_forest = np.array([0.16, 0.42, 0.22], dtype=np.float32)
    c_puna = np.array([0.52, 0.48, 0.28], dtype=np.float32)
    c_granite = np.array([0.48, 0.45, 0.42], dtype=np.float32)
    c_snow = np.array([0.97, 0.985, 1.00], dtype=np.float32)
    c_ice = np.array([0.56, 0.84, 0.98], dtype=np.float32)

    base = c_forest[None, None, :] * (1.0 - t_valley[..., None]) + c_puna[None, None, :] * t_valley[..., None]
    base = base * (1.0 - t_puna[..., None]) + c_granite[None, None, :] * t_puna[..., None]
    snow_col = c_snow[None, None, :] * (1.0 - 0.32 * slope[..., None]) + c_ice[None, None, :] * (0.32 * slope[..., None])
    snow_mask = np.clip(np.maximum(t_snow, t_glacier * 0.92), 0.0, 1.0)
    rgb = base * (1.0 - snow_mask[..., None]) + snow_col * snow_mask[..., None]
    return np.clip(rgb, 0.0, 1.0)


def _dual_rgb(dual: np.ndarray, dem: np.ndarray) -> np.ndarray:
    """Mapa científico Dual (-100 helada azul .. 0 granito .. +100 incendio carmesí)."""
    base = _biome_rgb(dem) * 0.48 + np.array([0.24, 0.25, 0.28], dtype=np.float32) * 0.52
    fire_w = np.clip((dual - 12.0) / 76.0, 0.0, 1.0)
    frost_w = np.clip((-dual - 12.0) / 76.0, 0.0, 1.0)

    c_amber = np.array([0.92, 0.56, 0.20], dtype=np.float32)
    c_crim = np.array([0.88, 0.20, 0.18], dtype=np.float32)
    c_fire = c_amber[None, None, :] * (1.0 - fire_w[..., None]) + c_crim[None, None, :] * fire_w[..., None]

    c_sky = np.array([0.28, 0.68, 0.94], dtype=np.float32)
    c_deep = np.array([0.09, 0.34, 0.76], dtype=np.float32)
    c_frost = c_sky[None, None, :] * (1.0 - frost_w[..., None]) + c_deep[None, None, :] * frost_w[..., None]

    out = base * (1.0 - fire_w[..., None] * 0.88) + c_fire * (fire_w[..., None] * 0.88)
    out = out * (1.0 - frost_w[..., None] * 0.88) + c_frost * (frost_w[..., None] * 0.88)
    return np.clip(out, 0.0, 1.0)


def _fire_rgb(fire: np.ndarray, dem: np.ndarray) -> np.ndarray:
    base = _biome_rgb(dem) * 0.42 + np.array([0.22, 0.20, 0.22], dtype=np.float32) * 0.58
    w = np.clip((fire - 18.0) / 74.0, 0.0, 1.0)
    c_gold = np.array([0.93, 0.68, 0.24], dtype=np.float32)
    c_vermil = np.array([0.90, 0.22, 0.16], dtype=np.float32)
    c_hot = c_gold[None, None, :] * (1.0 - w[..., None]) + c_vermil[None, None, :] * w[..., None]
    return np.clip(base * (1.0 - w[..., None] * 0.90) + c_hot * (w[..., None] * 0.90), 0.0, 1.0)


def _frost_rgb(frost: np.ndarray, dem: np.ndarray) -> np.ndarray:
    base = _biome_rgb(dem) * 0.35 + np.array([0.11, 0.16, 0.26], dtype=np.float32) * 0.65
    w = np.clip((frost - 15.0) / 75.0, 0.0, 1.0)
    c_ice = np.array([0.45, 0.82, 0.98], dtype=np.float32)
    c_cobalt = np.array([0.12, 0.42, 0.84], dtype=np.float32)
    c_cold = c_cobalt[None, None, :] * (1.0 - w[..., None]) + c_ice[None, None, :] * w[..., None]
    return np.clip(base * (1.0 - w[..., None] * 0.90) + c_cold * (w[..., None] * 0.90), 0.0, 1.0)


def _gfs_rgb(dem_block: np.ndarray) -> np.ndarray:
    t = np.clip((dem_block - 800.0) / 4200.0, 0.0, 1.0)
    c_lo = np.array([0.52, 0.44, 0.38], dtype=np.float32)
    c_mid = np.array([0.44, 0.50, 0.58], dtype=np.float32)
    c_hi = np.array([0.62, 0.72, 0.82], dtype=np.float32)
    out = np.where(
        t[..., None] < 0.5,
        c_lo[None, None, :] * (1.0 - t[..., None] * 2.0) + c_mid[None, None, :] * (t[..., None] * 2.0),
        c_mid[None, None, :] * (1.0 - (t[..., None] - 0.5) * 2.0) + c_hi[None, None, :] * ((t[..., None] - 0.5) * 2.0),
    )
    return np.clip(out, 0.0, 1.0)


def _frames_to_gif(frames_dir: Path, out_gif: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg no está disponible en PATH")
    palette = frames_dir / "palette.png"
    pattern = str(frames_dir / "frame_%03d.png")
    subprocess.run(
        [
            ffmpeg, "-y", "-framerate", str(fps), "-i", pattern,
            "-vf", "palettegen=max_colors=160:stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg, "-y", "-framerate", str(fps), "-i", pattern, "-i", str(palette),
            "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop", "0",
            str(out_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def build_hero_cordillera_svg(dem: np.ndarray, payload: dict[str, Any]) -> None:
    cf = payload["counterfactual"]
    wind_om = float(cf["wind8_omission_pct_gfs"])
    fire_om = float(cf["fire_omission_pct_gfs"])
    false_elim = int(cf["frost_false_alarms_eliminated"])
    delta_t = float(cf["max_abs_delta_t_c"])
    dem_max = int(round(float(dem.max())))

    # Extrae 5 perfiles SRTM reales (sur -> norte) cruzando el macizo del Huascarán
    rows = [18, 28, 36, 42, 50]
    slice_paths: list[str] = []
    slice_fills = ["#19324D", "#224666", "#2D5A7B", "#3A6E8C", "#4A7A62"]
    for idx, r in enumerate(rows):
        prof = dem[r, :]  # 35 puntos Oeste -> Este
        x_start = 668 + idx * 8
        x_end = 1132 + idx * 4
        y_base = 228 + idx * 9
        pts = []
        for c_i, val in enumerate(prof):
            px = x_start + (c_i / (len(prof) - 1)) * (x_end - x_start)
            py = y_base - (float(val) / 5850.0) * 124.0
            pts.append(f"{px:.1f},{py:.1f}")
        d_poly = f"M{x_start:.1f},{y_base:.1f} L" + " L".join(pts) + f" L{x_end:.1f},{y_base:.1f} Z"
        stroke_col = "#E2BE63" if idx == 3 else ("#7DD3FC" if idx == 4 else "#94A3B8")
        stroke_w = "1.7" if idx == 3 else "1.0"
        slice_paths.append(
            f'<path d="{d_poly}" fill="{slice_fills[idx]}" fill-opacity="{0.42 + idx * 0.10:.2f}" '
            f'stroke="{stroke_col}" stroke-width="{stroke_w}" stroke-opacity="0.88"/>'
        )

    # Perfil principal nieve (> 4,200 m) sobre la fila del Huascarán (row 42)
    prof_h = dem[42, :]
    snow_pts = []
    for c_i, val in enumerate(prof_h):
        if val >= 4150:
            px = 692 + (c_i / (len(prof_h) - 1)) * 452
            py = 255 - (float(val) / 5850.0) * 124.0
            snow_pts.append(f"{px:.1f},{py:.1f}")
    snow_crest = (
        f'<polyline points="{" ".join(snow_pts)}" fill="none" stroke="#F8FAFC" stroke-width="2.4" stroke-linecap="round"/>'
        if len(snow_pts) >= 2 else ""
    )

    svg = f"""<svg viewBox="0 0 1200 364" width="1200" height="364" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="KallpaCOER 3D — Cordillera Blanca 3 km · Equipo IAlaMichi">
  <defs>
    <pattern id="draftGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#09090B" stroke-opacity="0.045" stroke-width="1"/>
    </pattern>
    <linearGradient id="skyStage" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#07162E"/>
      <stop offset="56%" stop-color="#1E436E"/>
      <stop offset="100%" stop-color="#D9B684" stop-opacity="0.72"/>
    </linearGradient>
    <linearGradient id="dayNightBar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#EBD2A4"/>
      <stop offset="25%" stop-color="#3B82C4"/>
      <stop offset="50%" stop-color="#0B1F42"/>
      <stop offset="75%" stop-color="#D96B38"/>
      <stop offset="100%" stop-color="#E2BE63"/>
    </linearGradient>
    <linearGradient id="scanBeam" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#E2BE63" stop-opacity="0"/>
      <stop offset="50%" stop-color="#E2BE63" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#E2BE63" stop-opacity="0"/>
    </linearGradient>
    <style>
      .wind-dash {{ animation: windFlow 2.2s linear infinite; }}
      @keyframes windFlow {{
        from {{ stroke-dashoffset: 36; }}
        to {{ stroke-dashoffset: 0; }}
      }}
    </style>
  </defs>

  <!-- Crisp paper Neo-Brutalist architectural frame (GitHub Light & Dark safe) -->
  <rect x="2" y="2" width="1196" height="360" fill="#F8F8FA" stroke="#09090B" stroke-width="2.2"/>
  <rect x="2" y="2" width="1196" height="360" fill="url(#draftGrid)"/>
  <rect x="2" y="2" width="1196" height="5" fill="url(#dayNightBar)"/>

  <!-- Top Editorial Masthead -->
  <text x="38" y="34" font-family="JetBrains Mono, Liberation Mono, monospace" font-size="10.5" font-weight="700" letter-spacing="1.4" fill="#1D4ED8">CORDILLERA BLANCA · ÁNCASH · 27 KM → 3 KM</text>
  <text x="614" y="34" text-anchor="end" font-family="JetBrains Mono, Liberation Mono, monospace" font-size="10.5" font-weight="700" letter-spacing="1.1" fill="#09090B">HACKATHON IA PUCP 2026</text>
  <line x1="38" y1="44" x2="614" y2="44" stroke="#09090B" stroke-width="1.5"/>

  <!-- Left Editorial Display -->
  <text x="38" y="106" font-family="Archivo Black, Impact, Liberation Sans, sans-serif" font-size="48" font-weight="900" letter-spacing="-1.2" fill="#09090B">KALLPACOER</text>
  <rect x="424" y="68" width="66" height="34" fill="#E2BE63" stroke="#09090B" stroke-width="2" transform="rotate(-1.8 457 85)"/>
  <text x="457" y="91" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="15" font-weight="800" fill="#09090B" transform="rotate(-1.8 457 85)">3 KM</text>

  <text x="38" y="136" font-family="Space Grotesk, Inter, Liberation Sans, sans-serif" font-size="16.5" font-weight="700" fill="#1D4ED8">Downscaling Climático 3D y Centro de Mando Operativo</text>
  <text x="38" y="160" font-family="Inter, Liberation Sans, sans-serif" font-size="12.8" fill="#3F3F46">AndesResUNetFiLM refina pronósticos GFS (27 km) con topografía SRTM real</text>
  <text x="38" y="178" font-family="Inter, Liberation Sans, sans-serif" font-size="12.8" fill="#3F3F46">para alertas duales de incendios (IFIA), heladas (IHA) y simulación +6 h.</text>

  <!-- 4-Column Typographic KPI Ledger -->
  <line x1="38" y1="198" x2="614" y2="198" stroke="#09090B" stroke-opacity="0.24" stroke-width="1"/>
  <g transform="translate(38, 218)">
    <text x="0" y="0" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#71717A">RÁFAGAS OMITIDAS</text>
    <text x="0" y="25" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="20" fill="#D63B42">{wind_om:.0f}%</text>
    <line x1="138" y1="-10" x2="138" y2="33" stroke="#09090B" stroke-opacity="0.18"/>

    <text x="152" y="0" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#71717A">FOCOS OMITIDOS</text>
    <text x="152" y="25" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="20" fill="#9C7112">{fire_om:.1f}%</text>
    <line x1="288" y1="-10" x2="288" y2="33" stroke="#09090B" stroke-opacity="0.18"/>

    <text x="302" y="0" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#71717A">FALSAS EVITADAS</text>
    <text x="302" y="25" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="20" fill="#0284C7">{false_elim:,}</text>
    <line x1="438" y1="-10" x2="438" y2="33" stroke="#09090B" stroke-opacity="0.18"/>

    <text x="452" y="0" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#71717A">DESVÍO TÉRMICO</text>
    <text x="452" y="25" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="20" fill="#109E6D">±{delta_t:.1f}°C</text>
  </g>

  <!-- Equipo IAlaMichi — 4 integrantes visibles en Sección 1 -->
  <line x1="38" y1="268" x2="614" y2="268" stroke="#09090B" stroke-width="1.5"/>
  <text x="38" y="287" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="800" letter-spacing="1.4" fill="#9C7112">EQUIPO IALAMICHI</text>
  <text x="38" y="308" font-family="Inter, Liberation Sans, sans-serif" font-size="11.6" font-weight="700" fill="#09090B">Matias Dario Huerta Cruz (Líder)  ·  Verennise Mary Quispitongo León</text>
  <text x="38" y="328" font-family="Inter, Liberation Sans, sans-serif" font-size="11.6" font-weight="700" fill="#09090B">Paola Andrea Centeno Bazan  ·  César Alejandro Aarón Apcho Meneses</text>
  <text x="38" y="348" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#71717A">SRTM {dem_max:,} m · 12 Capítulos 3D · Laboratorio Modo Claro / Oscuro</text>

  <!-- Right Live 3D Cordillera Profile Stage -->
  <rect x="642" y="22" width="534" height="320" fill="url(#skyStage)" stroke="#09090B" stroke-width="2"/>
  <rect x="642" y="22" width="534" height="28" fill="#09090B" fill-opacity="0.72"/>
  <text x="658" y="40" font-family="JetBrains Mono, monospace" font-size="10" font-weight="700" fill="#E2BE63">RELIEVE REAL SRTM 70×35 · HUASCARÁN {dem_max:,} M</text>
  <text x="1162" y="40" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#7DD3FC">17×13 → 70×35</text>

  <!-- Coarse GFS 27 km overlay grid on left edge of 3D stage -->
  <g stroke="#FFFFFF" stroke-opacity="0.14" stroke-width="0.9">
    <line x1="686" y1="56" x2="686" y2="296"/>
    <line x1="756" y1="56" x2="756" y2="296"/>
    <line x1="826" y1="56" x2="826" y2="296"/>
    <line x1="650" y1="120" x2="860" y2="120"/>
    <line x1="650" y1="190" x2="860" y2="190"/>
  </g>

  <!-- Stacked Real SRTM Cordillera Blanca 3D Ridge Slices -->
  {"".join(slice_paths)}
  {snow_crest}

  <!-- Animated Downscaling Scan Beam (27 km -> 3 km) -->
  <rect x="670" y="54" width="38" height="246" fill="url(#scanBeam)">
    <animateTransform attributeName="transform" type="translate" values="0 0; 450 0; 0 0" dur="5.2s" repeatCount="indefinite"/>
  </rect>

  <!-- Animated Wind Streamlines over peaks -->
  <path id="wPath1" d="M 664 162 C 740 132, 825 96, 910 88 S 1060 112, 1158 96" fill="none" stroke="#E2BE63" stroke-width="1.6" stroke-dasharray="7 5" class="wind-dash"/>
  <circle r="3.6" fill="#E2BE63">
    <animateMotion dur="2.9s" repeatCount="indefinite" path="M 664 162 C 740 132, 825 96, 910 88 S 1060 112, 1158 96"/>
  </circle>

  <path id="wPath2" d="M 664 196 C 752 174, 840 134, 932 126 S 1074 148, 1158 134" fill="none" stroke="#7DD3FC" stroke-width="1.4" stroke-dasharray="6 5" class="wind-dash"/>
  <circle r="3.2" fill="#7DD3FC">
    <animateMotion dur="3.4s" begin="0.8s" repeatCount="indefinite" path="M 664 196 C 752 174, 840 134, 932 126 S 1074 148, 1158 134"/>
  </circle>

  <!-- Pulsing Peak & Dispatch Beacons -->
  <g transform="translate(894, 125)">
    <circle r="8" fill="#E2BE63" fill-opacity="0.25">
      <animate attributeName="r" values="4;13;4" dur="2.4s" repeatCount="indefinite"/>
      <animate attributeName="opacity" values="0.9;0.1;0.9" dur="2.4s" repeatCount="indefinite"/>
    </circle>
    <circle r="3.2" fill="#FFFFFF"/>
    <text x="10" y="-4" font-family="JetBrains Mono, monospace" font-size="9" font-weight="700" fill="#F8FAFC">HUASCARÁN</text>
  </g>
  <g transform="translate(792, 204)">
    <circle r="7" fill="#E5484D" fill-opacity="0.34">
      <animate attributeName="r" values="3;11;3" dur="1.9s" repeatCount="indefinite"/>
      <animate attributeName="opacity" values="0.95;0.15;0.95" dur="1.9s" repeatCount="indefinite"/>
    </circle>
    <circle r="3" fill="#E5484D"/>
    <line x1="-5" y1="0" x2="-20" y2="-10" stroke="#FCA5A5" stroke-width="1" stroke-opacity="0.85"/>
    <rect x="-112" y="-22" width="90" height="17" fill="#09090B" fill-opacity="0.78" stroke="#E5484D" stroke-width="0.9"/>
    <text x="-67" y="-10" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.2" font-weight="700" fill="#FCA5A5">YUNGAY · IFIA</text>
  </g>

  <!-- Bottom Telemetry Strip inside 3D Stage -->
  <rect x="642" y="306" width="534" height="36" fill="#09090B" fill-opacity="0.86"/>
  <text x="658" y="328" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#34D399">● BIOMAS &lt; 3,600 M</text>
  <text x="822" y="328" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#E2BE63">● GLACIAR &gt; 4,200 M</text>
  <text x="1162" y="328" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#F8FAFC">4.15 MB · &lt; 0.2 s</text>
</svg>
"""
    (ASSETS_DIR / "hero_cordillera_3d.svg").write_text(svg.strip() + "\n", encoding="utf-8")


def build_pipeline_svg() -> None:
    svg = """<svg viewBox="0 0 1200 256" width="1200" height="256" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Arquitectura animada de downscaling climático KallpaCOER 3D">
  <defs>
    <style>
      .pipe-dash { animation: pipeRun 1.8s linear infinite; }
      @keyframes pipeRun {
        from { stroke-dashoffset: 32; }
        to { stroke-dashoffset: 0; }
      }
    </style>
  </defs>

  <rect x="2" y="2" width="1196" height="252" fill="#F8F8FA" stroke="#09090B" stroke-width="2"/>
  <text x="28" y="29" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="800" letter-spacing="1.2" fill="#09090B">ARQUITECTURA OPERATIVA EN TIEMPO REAL — GFS 27 KM → ANDESRESUNETFILM → DESPACHO COER 3 KM</text>
  <line x1="28" y1="39" x2="1172" y2="39" stroke="#09090B" stroke-opacity="0.2" stroke-width="1.2"/>

  <!-- Node 01: GFS Input -->
  <rect x="28" y="60" width="218" height="170" fill="#FFFFFF" stroke="#09090B" stroke-width="2"/>
  <rect x="28" y="60" width="218" height="5" fill="#1D4ED8"/>
  <text x="44" y="86" font-family="JetBrains Mono, monospace" font-size="10" font-weight="800" fill="#1D4ED8">01 // ENTRADA GLOBAL</text>
  <text x="44" y="114" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="19" fill="#09090B">GFS 27 KM</text>
  <line x1="44" y1="126" x2="230" y2="126" stroke="#09090B" stroke-opacity="0.16"/>
  <text x="44" y="148" font-family="JetBrains Mono, monospace" font-size="10" fill="#3F3F46">Grilla 17 × 13 (221 celdas)</text>
  <text x="44" y="168" font-family="JetBrains Mono, monospace" font-size="10" fill="#09090B">RH · T 2m · U 10m · V 10m</text>
  <text x="44" y="192" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#71717A">Open-Meteo + Caché local</text>
  <text x="44" y="212" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#1D4ED8">48 h continuas · 0 API keys</text>

  <!-- Link 1 -> 2 -->
  <line x1="246" y1="145" x2="298" y2="145" stroke="#1D4ED8" stroke-width="2.2" stroke-dasharray="6 4" class="pipe-dash"/>
  <circle r="4" fill="#1D4ED8"><animateMotion path="M246,145 L298,145" dur="1.4s" repeatCount="indefinite"/></circle>

  <!-- Node 02: AndesResUNetFiLM -->
  <rect x="298" y="60" width="268" height="170" fill="#FFFFFF" stroke="#09090B" stroke-width="2"/>
  <rect x="298" y="60" width="268" height="5" fill="#E2BE63"/>
  <text x="314" y="86" font-family="JetBrains Mono, monospace" font-size="10" font-weight="800" fill="#9C7112">02 // DOWNSCALING NEURONAL</text>
  <text x="314" y="114" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="18.5" fill="#09090B">AndesResUNetFiLM</text>
  <line x1="314" y1="126" x2="550" y2="126" stroke="#09090B" stroke-opacity="0.16"/>
  <text x="314" y="148" font-family="JetBrains Mono, monospace" font-size="10" fill="#09090B">Fusión DEM SRTM + ∇DEM + UTC</text>
  <text x="314" y="168" font-family="JetBrains Mono, monospace" font-size="10" fill="#3F3F46">Compuerta residual Spin-Up 00Z</text>
  <text x="314" y="192" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#71717A">655k parámetros · 4.15 MB</text>
  <text x="314" y="212" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#9C7112">Inferencia 24 h: &lt; 0.2 s en CPU</text>

  <!-- Link 2 -> 3 -->
  <line x1="566" y1="145" x2="618" y2="145" stroke="#9C7112" stroke-width="2.2" stroke-dasharray="6 4" class="pipe-dash"/>
  <circle r="4" fill="#E2BE63" stroke="#09090B" stroke-width="1"><animateMotion path="M566,145 L618,145" dur="1.4s" begin="0.3s" repeatCount="indefinite"/></circle>

  <!-- Node 03: WRF 3 km Grid -->
  <rect x="618" y="60" width="222" height="170" fill="#FFFFFF" stroke="#09090B" stroke-width="2"/>
  <rect x="618" y="60" width="222" height="5" fill="#0284C7"/>
  <text x="634" y="86" font-family="JetBrains Mono, monospace" font-size="10" font-weight="800" fill="#0284C7">03 // MALLA LOCAL</text>
  <text x="634" y="114" font-family="Archivo Black, Liberation Sans, sans-serif" font-size="19" fill="#09090B">WRF 3 KM</text>
  <line x1="634" y1="126" x2="824" y2="126" stroke="#09090B" stroke-opacity="0.16"/>
  <text x="634" y="148" font-family="JetBrains Mono, monospace" font-size="10" fill="#09090B">70 × 35 (2,450 celdas)</text>
  <text x="634" y="168" font-family="JetBrains Mono, monospace" font-size="10" fill="#3F3F46">Factor 9×9 (81× densidad)</text>
  <text x="634" y="192" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#71717A">Relieve 115 m – 5,782 m</text>
  <text x="634" y="212" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#0284C7">Rescate de quebradas PNH</text>

  <!-- Bifurcated Animated Links 3 -> 4A / 4B / 4C -->
  <path d="M840,145 C866,145 866,86 894,86" fill="none" stroke="#D63B42" stroke-width="2" stroke-dasharray="5 4" class="pipe-dash"/>
  <circle r="3.5" fill="#D63B42"><animateMotion path="M840,145 C866,145 866,86 894,86" dur="1.6s" repeatCount="indefinite"/></circle>

  <line x1="840" y1="145" x2="894" y2="145" stroke="#0284C7" stroke-width="2" stroke-dasharray="5 4" class="pipe-dash"/>
  <circle r="3.5" fill="#0284C7"><animateMotion path="M840,145 L894,145" dur="1.6s" begin="0.4s" repeatCount="indefinite"/></circle>

  <path d="M840,145 C866,145 866,204 894,204" fill="none" stroke="#109E6D" stroke-width="2" stroke-dasharray="5 4" class="pipe-dash"/>
  <circle r="3.5" fill="#109E6D"><animateMotion path="M840,145 C866,145 866,204 894,204" dur="1.6s" begin="0.8s" repeatCount="indefinite"/></circle>

  <!-- Output Cards 4A, 4B, 4C -->
  <rect x="894" y="60" width="278" height="49" fill="#FFFFFF" stroke="#09090B" stroke-width="1.8"/>
  <rect x="894" y="60" width="6" height="49" fill="#D63B42"/>
  <text x="910" y="80" font-family="Space Grotesk, sans-serif" font-size="12.5" font-weight="700" fill="#09090B">IFIA + Simulador Rothermel 3D</text>
  <text x="910" y="98" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#D63B42">Frentes +1 h / +3 h / +6 h · Yungay 3,374 ha</text>

  <rect x="894" y="120" width="278" height="49" fill="#FFFFFF" stroke="#09090B" stroke-width="1.8"/>
  <rect x="894" y="120" width="6" height="49" fill="#0284C7"/>
  <text x="910" y="140" font-family="Space Grotesk, sans-serif" font-size="12.5" font-weight="700" fill="#09090B">IHA · Helada Negra vs Escarcha</text>
  <text x="910" y="158" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#0284C7">Descarta 5,685 falsas alarmas en valles</text>

  <rect x="894" y="180" width="278" height="50" fill="#FFFFFF" stroke="#09090B" stroke-width="1.8"/>
  <rect x="894" y="180" width="6" height="50" fill="#109E6D"/>
  <text x="910" y="200" font-family="Space Grotesk, sans-serif" font-size="12.5" font-weight="700" fill="#09090B">Despacho COER · Asistente y SIG</text>
  <text x="910" y="218" font-family="JetBrains Mono, monospace" font-size="9" fill="#109E6D">18 sectores · 9 bases · TXT · CSV · GeoJSON</text>
</svg>
"""
    (ASSETS_DIR / "downscaling_pipeline_animated.svg").write_text(svg.strip() + "\n", encoding="utf-8")


def build_turntable_gif(dem: np.ndarray, payload: dict[str, Any]) -> None:
    """Órbita 3D real sobre la Cordillera Blanca con morphing Biomas -> GFS 27 km -> IFIA -> IHA."""
    summary = payload["hourly_summary"]
    hf = int(max(summary, key=lambda h: (h["fire_p95"], h["mod_fire_cells"]))["index"])
    hc = int(max(summary, key=lambda h: (h["frost_p95"], h["mod_frost_cells"]))["index"])

    f3 = payload["fields_3km"]
    fire3 = np.asarray(f3["fire"][hf], dtype=np.float32)
    frost3 = np.asarray(f3["frost"][hc], dtype=np.float32)
    u3 = np.asarray(f3["u"][hf], dtype=np.float32)
    v3 = np.asarray(f3["v"][hf], dtype=np.float32)

    out_h, out_w = 100, 50
    dem_hi = _bilinear_resize(dem, out_h, out_w)
    dem_gfs = _bilinear_resize(_blockify_gfs(dem, 9), out_h, out_w)
    fire_hi = _bilinear_resize(fire3, out_h, out_w)
    frost_hi = _bilinear_resize(frost3, out_h, out_w)

    rgb_biome = _biome_rgb(dem_hi)
    rgb_gfs = _gfs_rgb(dem_gfs)
    rgb_fire = _fire_rgb(fire_hi, dem_hi)
    rgb_frost = _frost_rgb(frost_hi, dem_hi)

    X, Y = np.meshgrid(np.linspace(-14, 14, out_w), np.linspace(-28, 28, out_h))

    # Submuestra vectores de viento para fase IFIA
    qv_r = np.arange(4, 66, 6)
    qv_c = np.arange(3, 32, 5)
    QC, QR = np.meshgrid(qv_c, qv_r)
    QX = (QC / 34.0) * 28.0 - 14.0
    QY = (QR / 69.0) * 56.0 - 28.0
    QZ = dem[QR, QC] / 520.0 + 0.55
    QU = u3[QR, QC] * 0.28
    QV = v3[QR, QC] * 0.28

    phases = [
        ("01 · BIOMAS NATURALES", "Bosques < 3,600 m · Nieve y glaciares > 4,200 m", "#109E6D", "#0E1726"),
        ("02 · GFS GLOBAL 27 KM", "Bloques planos 9×9 borran quebradas y cumbres", "#94A3B8", "#111A29"),
        ("03 · INCENDIO 3 KM (IFIA)", "Ráfagas canalizadas y focos reales en Yungay / Llanganuco", "#E5484D", "#1B1218"),
        ("04 · HELADA NOCTURNA (IHA)", "Frío real en alta puna · 5,685 falsas alarmas descartadas", "#38BDF8", "#071122"),
    ]

    n_frames = 60
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for i in range(n_frames):
            phase_f = (i / n_frames) * 4.0
            p_idx = int(phase_f) % 4
            local_t = phase_f - int(phase_f)
            blend = max(0.0, min(1.0, (local_t - 0.78) / 0.22)) if local_t > 0.78 else 0.0
            next_idx = (p_idx + 1) % 4

            rgbs = [rgb_biome, rgb_gfs, rgb_fire, rgb_frost]
            z_mats = [dem_hi, dem_gfs * 0.72 + dem_hi * 0.28, dem_hi, dem_hi]

            cur_rgb = rgbs[p_idx] * (1.0 - blend) + rgbs[next_idx] * blend
            cur_z = (z_mats[p_idx] * (1.0 - blend) + z_mats[next_idx] * blend) / 520.0

            azim = -128.0 + (i / n_frames) * 360.0
            elev_deg = 27.0 + 5.5 * math.sin(2 * math.pi * i / n_frames)
            title, subtitle, accent, bg = phases[p_idx]

            fig = plt.figure(figsize=(9.0, 4.6), dpi=100, facecolor=bg)
            ax = fig.add_axes([0.0, 0.04, 1.0, 0.86], projection="3d", facecolor=bg)
            ax.set_axis_off()

            ls = LightSource(azdeg=(azim + 75) % 360, altdeg=38)
            shaded = ls.shade_rgb(cur_rgb, cur_z, vert_exag=1.65, fraction=0.92)

            ax.plot_surface(
                X, Y, cur_z,
                facecolors=shaded,
                rstride=1, cstride=1,
                linewidth=0, antialiased=False, shade=False,
            )

            # Vectores de viento visibles en la fase IFIA
            if p_idx == 2:
                ax.quiver(
                    QX, QY, QZ, QU, QV, np.zeros_like(QU),
                    color="#E2BE63", linewidth=1.1, arrow_length_ratio=0.35, alpha=0.88,
                )

            ax.set_xlim(-15, 15)
            ax.set_ylim(-28.5, 28.5)
            ax.set_zlim(0.4, 12.2)
            ax.set_box_aspect((1.0, 1.82, 0.58), zoom=1.42)
            ax.view_init(elev=elev_deg, azim=azim)

            # Cabecera editorial limpia
            fig.text(0.032, 0.935, "KALLPACOER 3D · CORDILLERA BLANCA (SRTM 70×35)", color="#94A3B8", fontsize=8.5, family="monospace", weight="bold")
            fig.text(0.032, 0.885, title, color=accent, fontsize=13.5, family="sans-serif", weight="bold")
            fig.text(0.032, 0.842, subtitle, color="#E2E8F0", fontsize=9.2, family="sans-serif")
            fig.text(0.968, 0.935, f"AZIM {int(azim % 360):03d}° · 24–25 JUN 2024", ha="right", color="#E2BE63", fontsize=8.5, family="monospace")

            # Barra de progreso inferior 2px
            prog = (i + 1) / n_frames
            bar_ax = fig.add_axes([0.032, 0.035, 0.936, 0.012])
            bar_ax.set_axis_off()
            bar_ax.barh(0, 1.0, color="#334155", height=1.0)
            bar_ax.barh(0, prog, color=accent, height=1.0)
            bar_ax.set_xlim(0, 1)

            fig.savefig(tmp_dir / f"frame_{i:03d}.png", dpi=100, facecolor=bg)
            plt.close(fig)

        _frames_to_gif(tmp_dir, ASSETS_DIR / "cordillera_3d_turntable.gif", fps=15)


def build_gfs_vs_3km_gif(dem: np.ndarray, payload: dict[str, Any]) -> None:
    """Comparativa 3D animada lado a lado (GFS 27 km vs KallpaCOER 3 km) hora a hora."""
    times = payload["times"]
    summary = payload["hourly_summary"]
    f3_dual = payload["fields_3km"]["dual"]
    fg_dual = payload["fields_gfs"]["dual"]

    out_h, out_w = 84, 42
    dem_hi = _bilinear_resize(dem, out_h, out_w)
    dem_gfs = _bilinear_resize(_blockify_gfs(dem, 9), out_h, out_w)
    X, Y = np.meshgrid(np.linspace(-14, 14, out_w), np.linspace(-28, 28, out_h))
    z_hi = dem_hi / 520.0
    z_gfs = (dem_gfs * 0.70 + dem_hi * 0.30) / 520.0

    # Selecciona 36 horas representativas del episodio de 48 h
    n_tot = len(times)
    frame_hours = [int(round(k * (n_tot - 1) / 35)) for k in range(36)]
    bg = "#0A0E17"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fi, h_idx in enumerate(frame_hours):
            t_info = times[h_idx]
            s_info = summary[h_idx]
            d3 = _bilinear_resize(np.asarray(f3_dual[h_idx], dtype=np.float32), out_h, out_w)
            dg = _bilinear_resize(_blockify_gfs(np.asarray(fg_dual[h_idx], dtype=np.float32), 9), out_h, out_w)

            rgb3 = _dual_rgb(d3, dem_hi)
            rgbg = _dual_rgb(dg, dem_gfs)

            azim = -124.0 + 18.0 * math.sin(2 * math.pi * fi / 36.0)
            ls = LightSource(azdeg=315, altdeg=40)
            sh_gfs = ls.shade_rgb(rgbg, z_gfs, vert_exag=1.5, fraction=0.88)
            sh_3km = ls.shade_rgb(rgb3, z_hi, vert_exag=1.7, fraction=0.92)

            fig = plt.figure(figsize=(9.6, 4.4), dpi=100, facecolor=bg)

            ax1 = fig.add_axes([0.00, 0.06, 0.495, 0.78], projection="3d", facecolor=bg)
            ax1.set_axis_off()
            ax1.plot_surface(X, Y, z_gfs, facecolors=sh_gfs, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
            ax1.set_xlim(-15, 15); ax1.set_ylim(-28.5, 28.5); ax1.set_zlim(0.4, 12.2)
            ax1.set_box_aspect((1.0, 1.82, 0.58), zoom=1.40)
            ax1.view_init(elev=29, azim=azim)

            ax2 = fig.add_axes([0.505, 0.06, 0.495, 0.78], projection="3d", facecolor=bg)
            ax2.set_axis_off()
            ax2.plot_surface(X, Y, z_hi, facecolors=sh_3km, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
            ax2.set_xlim(-15, 15); ax2.set_ylim(-28.5, 28.5); ax2.set_zlim(0.4, 12.2)
            ax2.set_box_aspect((1.0, 1.82, 0.58), zoom=1.40)
            ax2.view_init(elev=29, azim=azim)

            # Línea divisoria central 1px
            sep_ax = fig.add_axes([0.499, 0.09, 0.002, 0.75])
            sep_ax.set_axis_off()
            sep_ax.axvspan(0, 1, color="#334155")

            # Cabeceras y telemetría horaria real
            regime = "TARDE SECA · IFIA" if "Incendios" in t_info["regime"] else ("MADRUGADA · IHA" if "Heladas" in t_info["regime"] else "TRANSICIÓN")
            reg_col = "#F87171" if "IFIA" in regime else ("#38BDF8" if "IHA" in regime else "#E2BE63")

            fig.text(0.025, 0.925, "GFS GLOBAL 27 KM (REFERENCIA)", color="#94A3B8", fontsize=10.5, family="monospace", weight="bold")
            fig.text(0.525, 0.925, "KALLPACOER 3 KM (ANDESRESUNETFILM)", color="#E2BE63", fontsize=10.5, family="monospace", weight="bold")
            fig.text(0.025, 0.875, f"Focos GFS: {s_info['gfs_fire_cells']:3d} px  ·  Helada GFS: {s_info['gfs_frost_cells']:4d} px", color="#CBD5E1", fontsize=8.8, family="monospace")
            fig.text(0.525, 0.875, f"Focos 3km: {s_info['mod_fire_cells']:3d} px  ·  V máx: {s_info['wind_max']:4.1f} m/s  ·  T mín: {s_info['t_min_c']:5.1f}°C", color="#F8FAFC", fontsize=8.8, family="monospace")

            fig.text(0.025, 0.032, f"{t_info['lima_label']} PET  ·  {regime}", color=reg_col, fontsize=9.5, family="monospace", weight="bold")
            fig.text(0.975, 0.032, "Azul = Helada (IHA)   ·   Carmesí = Incendio (IFIA)", ha="right", color="#94A3B8", fontsize=8.4, family="monospace")

            fig.savefig(tmp_dir / f"frame_{fi:03d}.png", dpi=100, facecolor=bg)
            plt.close(fig)

        _frames_to_gif(tmp_dir, ASSETS_DIR / "gfs_vs_3km_compare.gif", fps=12)


def main() -> None:
    print("[KallpaCOER] Cargando modelo real y episodio 24–25 Jun 2024…")
    svc = ModelService()
    X_hist, times_hist, _ = svc.fetch_gfs(mode="historical", start_date="2024-06-24", end_date="2024-06-25")
    Y_mod, Y_gfs, elapsed_ms = svc.predict(X_hist, times_hist)
    meta = {**svc.meta, "inference_ms": round(elapsed_ms, 1), "inference_24h_ms": round(elapsed_ms * 24.0 / max(len(times_hist), 1), 1)}
    payload = build_operational_payload(Y_mod, Y_gfs, times_hist, svc.static, meta, mode="historical")
    dem = np.asarray(svc.static["dem"], dtype=np.float32)

    print("[1/4] Generando docs/assets/hero_cordillera_3d.svg…")
    build_hero_cordillera_svg(dem, payload)

    print("[2/4] Generando docs/assets/downscaling_pipeline_animated.svg…")
    build_pipeline_svg()

    print("[3/4] Renderizando docs/assets/cordillera_3d_turntable.gif (60 frames 3D)…")
    build_turntable_gif(dem, payload)

    print("[4/4] Renderizando docs/assets/gfs_vs_3km_compare.gif (36 frames lado a lado)…")
    build_gfs_vs_3km_gif(dem, payload)

    for p in sorted(ASSETS_DIR.iterdir()):
        size_kb = p.stat().st_size / 1024.0
        print(f"  ✓ {p.relative_to(REPO_ROOT)} ({size_kb:,.1f} KB)")


if __name__ == "__main__":
    main()
