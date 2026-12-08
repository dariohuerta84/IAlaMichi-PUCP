"""
Motor Físico Dual de Estación Seca (KallpaCOER 3D).

Transforma directamente las 4 salidas del modelo neuronal de downscaling a 3 km:
  Y: (H, 70, 35, 4) -> [RH (%), T (K), U (m/s), V (m/s)] + DEM (70, 35)
en dos índices físicos acoplados y auditables + auditoría contrafactual contra GFS 27 km:

  1. IFIA (0–100): Índice de Peligro de Incendio Forestal Andino
     - Déficit de Presión de Vapor (VPD, kPa) a partir de T y RH
     - Sequedad extrema (RH <= 35%)
     - Velocidad del viento W = sqrt(U² + V²)
     - Factor topográfico de propagación ladera arriba: alineación del vector viento (U, V)
       con el gradiente de elevación ∇(DEM) (física de propagación Rothermel).
     - Máscara ecológica de combustible vegetal andino (1,000 m – 4,650 m; excluye hielo glaciar >4,850 m).

  2. IHA (0–100): Índice de Helada Nocturna y Estrés Térmico
     - Temperatura superficial T (°C) y punto de rocío Td (Magnus)
     - Clasificación física: Helada Negra (baja RH / gran T-Td -> daño severo a cultivos) vs. Helada Blanca
     - Sensación térmica Wind Chill acoplando T + (U, V)
     - Exclusión de casquetes glaciares permanentes (>4,850 m) para alertas municipales/agrícolas.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from app.zones_ancash import bind_bases_to_grid, bind_zones_to_grid

COMPASS_8 = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]


def utc_to_lima_str(t_utc: str) -> tuple[str, str, int]:
    """Convierte 'YYYYMMDDHH' (UTC) a hora de Perú (UTC-5)."""
    dt_utc = datetime.strptime(str(t_utc), "%Y%m%d%H")
    dt_pe = dt_utc - timedelta(hours=5)
    label = dt_pe.strftime("%d/%m %H:00")
    iso = dt_pe.strftime("%Y-%m-%dT%H:00-05:00")
    return label, iso, dt_pe.hour


def compute_dewpoint_c(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Fórmula de Magnus-Tetens para punto de rocío (°C)."""
    rh_safe = np.clip(rh, 1.0, 100.0)
    a, b = 17.625, 243.04
    gamma = np.log(rh_safe / 100.0) + (a * t_c) / (b + t_c)
    return (b * gamma) / (a - gamma)


def compute_vpd_kpa(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Déficit de Presión de Vapor (kPa): mide el poder desecante del aire sobre el combustible."""
    es = 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))
    return np.maximum(0.0, es * (1.0 - np.clip(rh, 0.0, 100.0) / 100.0))


def compute_wind_chill_c(t_c: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """Sensación térmica (Wind Chill °C) cuando T <= 10 °C y viento >= 1.33 m/s."""
    v_kmh = np.maximum(wind_ms * 3.6, 4.8)
    wc = 13.12 + 0.6215 * t_c - 11.37 * (v_kmh ** 0.16) + 0.3965 * t_c * (v_kmh ** 0.16)
    return np.where((t_c <= 10.0) & (wind_ms >= 1.34), wc, t_c)


def wind_bearing_label(u: float, v: float) -> tuple[float, str]:
    """Dirección HACIA DONDE se propaga el viento/fuego (grados desde el Norte, horario)."""
    speed = math_hypot(u, v)
    if speed < 0.2:
        return 0.0, "Calma"
    # u = Oeste->Este (+x), v = Sur->Norte (+y); azimut meteorológico de propagación (hacia donde va)
    deg = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    idx = int(((deg + 22.5) % 360.0) // 45.0)
    return float(deg), COMPASS_8[idx]


def math_hypot(a: float, b: float) -> float:
    return float(np.hypot(a, b))


def compute_hazard_fields(Y: np.ndarray, dem: np.ndarray) -> dict[str, np.ndarray]:
    """
    Calcula todos los campos físicos 3D (H, 70, 35) a partir de Y (H, 70, 35, 4) y DEM (70, 35).
    """
    rh = np.clip(Y[..., 0], 0.0, 100.0).astype(np.float32)
    t_c = (Y[..., 1] - 273.15).astype(np.float32)
    u = Y[..., 2].astype(np.float32)
    v = Y[..., 3].astype(np.float32)
    wind = np.sqrt(u ** 2 + v ** 2).astype(np.float32)

    td_c = compute_dewpoint_c(t_c, rh).astype(np.float32)
    dd_c = (t_c - td_c).astype(np.float32)
    vpd = compute_vpd_kpa(t_c, rh).astype(np.float32)
    wc_c = compute_wind_chill_c(t_c, wind).astype(np.float32)

    # Gradiente topográfico del DEM (espaciado 3000 m por celda; fila 0 = sur -> eje 0 es +Norte = V)
    dz_dy, dz_dx = np.gradient(dem.astype(np.float32), 3000.0, 3000.0)
    slope_mag = np.sqrt(dz_dx ** 2 + dz_dy ** 2)  # adimensional (m/m), típicamente 0.0 a 0.35

    # Proyección del viento ladera arriba: (U, V) · ∇(DEM) > 0 acelera el frente de fuego
    upslope_push = np.maximum(0.0, u * dz_dx + v * dz_dy)  # m/s * pendiente
    topo_spread_factor = np.clip(1.0 + 1.8 * slope_mag[None] + 0.35 * upslope_push, 1.0, 1.65)

    # Máscara ecológica de combustible vegetal andino (valles, matorral, queñuales y pajonal hasta ~4,650 m)
    # Suave entre 4,500 m y 4,850 m para excluir roca desnuda y glaciares perpetuos
    fuel_mask = np.clip((4850.0 - dem) / 350.0, 0.0, 1.0).astype(np.float32)[None]

    # --- 1. IFIA: Índice de Peligro de Incendio Forestal Andino (0–100) ---
    # Sequedad (0..1): crítica por debajo de 35% RH
    dry_score = np.clip((58.0 - rh) / 42.0, 0.0, 1.0)
    # Poder desecante VPD (0..1): crítico > 1.2 kPa
    vpd_score = np.clip((vpd - 0.35) / 1.35, 0.0, 1.0)
    # Viento (0..1): crítico entre 5 y 11 m/s
    wind_score = np.clip((wind - 2.0) / 8.0, 0.0, 1.0)
    # Acoplamiento multiplicativo + aditivo: exige aire seco Y viento/VPD para disparar alerta alta
    fire_raw = (0.45 * dry_score + 0.25 * vpd_score + 0.30 * wind_score) * (0.45 + 0.55 * dry_score)
    fire_index = np.clip(fire_raw * topo_spread_factor * fuel_mask * 100.0, 0.0, 100.0).astype(np.float32)

    # --- 2. IHA: Índice de Helada Nocturna y Estrés Térmico (0–100) ---
    # Máscara habitable / agro-pastoril (excluye cumbres glaciares > 4,850 m)
    habitable_mask = np.clip((4850.0 - dem) / 300.0, 0.0, 1.0).astype(np.float32)[None]
    # Severidad térmica: empieza vigilancia en +3.5 °C, alerta en 0 °C, crítica en -3.5 °C
    cold_score = np.clip((3.5 - t_c) / 6.5, 0.0, 1.0)
    # Bono por helada negra (aire seco T <= 1 °C y RH < 55%) o Wind Chill extremo
    black_frost_bonus = np.where((t_c <= 1.0) & (rh < 55.0), 0.14, 0.0)
    wc_score = np.clip((-1.0 - wc_c) / 9.0, 0.0, 1.0)
    frost_raw = np.clip(0.72 * cold_score + 0.28 * wc_score + black_frost_bonus, 0.0, 1.0)
    frost_index = np.clip(frost_raw * habitable_mask * 100.0, 0.0, 100.0).astype(np.float32)

    # Clasificación dual por píxel: +fire_index si domina incendio, -frost_index si domina helada
    dual_signed = np.where(fire_index >= frost_index, fire_index, -frost_index).astype(np.float32)

    # Banderas binarias operativas (umbrales validados en el EDA de junio 2024)
    fire_alert = (fire_index >= 55.0) & (rh <= 38.0) & (wind >= 4.5)
    frost_alert = (t_c <= 0.5) & (dem[None] <= 4700.0)
    black_frost = (t_c <= 0.5) & (rh <= 55.0) & (dem[None] <= 4700.0)
    strong_wind = wind >= 8.0

    return {
        "rh": rh,
        "t_c": t_c,
        "u": u,
        "v": v,
        "wind": wind,
        "td_c": td_c,
        "dd_c": dd_c,
        "vpd": vpd,
        "wc_c": wc_c,
        "fire_index": fire_index,
        "frost_index": frost_index,
        "dual_signed": dual_signed,
        "fire_alert": fire_alert,
        "frost_alert": frost_alert,
        "black_frost": black_frost,
        "strong_wind": strong_wind,
    }


def alert_level(score: float) -> str:
    if score >= 70.0:
        return "CRITICO"
    if score >= 50.0:
        return "ALTO"
    if score >= 30.0:
        return "MODERADO"
    return "BAJO"


def build_operational_payload(
    Y_model: np.ndarray,
    Y_gfs: np.ndarray,
    times: np.ndarray,
    static: dict[str, np.ndarray],
    model_meta: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """
    Construye el paquete analítico y cartográfico completo para la API y la UI 3D.
    """
    dem = static["dem"].astype(np.float32)
    zones = bind_zones_to_grid(static)
    bases = bind_bases_to_grid(static)

    f_mod = compute_hazard_fields(Y_model, dem)
    f_gfs = compute_hazard_fields(Y_gfs, dem)

    n_hours = len(times)
    time_entries = []
    hourly_summary = []

    for h in range(n_hours):
        t_str = str(times[h])
        lima_label, lima_iso, lima_hour = utc_to_lima_str(t_str)
        utc_hour = int(t_str[-2:])
        is_spinup_00utc = utc_hour == 0

        # Conteos en dominio habitable/combustible
        mod_fire_cells = int(f_mod["fire_alert"][h].sum())
        gfs_fire_cells = int(f_gfs["fire_alert"][h].sum())
        mod_frost_cells = int(f_mod["frost_alert"][h].sum())
        gfs_frost_cells = int(f_gfs["frost_alert"][h].sum())
        mod_wind8_cells = int(f_mod["strong_wind"][h].sum())
        gfs_wind8_cells = int(f_gfs["strong_wind"][h].sum())

        time_entries.append(
            {
                "index": h,
                "utc": t_str,
                "utc_hour": utc_hour,
                "lima_label": lima_label,
                "lima_iso": lima_iso,
                "lima_hour": lima_hour,
                "is_00utc_spinup": is_spinup_00utc,
                "regime": "Madrugada (Heladas)" if lima_hour in (0, 1, 2, 3, 4, 5, 6, 7)
                else ("Tarde Seca (Incendios)" if lima_hour in (11, 12, 13, 14, 15, 16, 17) else "Transición"),
            }
        )
        hourly_summary.append(
            {
                "index": h,
                "lima_label": lima_label,
                "lima_hour": lima_hour,
                "fire_max": round(float(f_mod["fire_index"][h].max()), 1),
                "fire_p95": round(float(np.percentile(f_mod["fire_index"][h], 95)), 1),
                "frost_max": round(float(f_mod["frost_index"][h].max()), 1),
                "frost_p95": round(float(np.percentile(f_mod["frost_index"][h], 95)), 1),
                "t_min_c": round(float(f_mod["t_c"][h].min()), 1),
                "t_max_c": round(float(f_mod["t_c"][h].max()), 1),
                "rh_min": round(float(f_mod["rh"][h].min()), 1),
                "wind_max": round(float(f_mod["wind"][h].max()), 1),
                "mod_fire_cells": mod_fire_cells,
                "gfs_fire_cells": gfs_fire_cells,
                "mod_frost_cells": mod_frost_cells,
                "gfs_frost_cells": gfs_frost_cells,
                "mod_wind8_cells": mod_wind8_cells,
                "gfs_wind8_cells": gfs_wind8_cells,
            }
        )

    # Análisis contrafactual global del periodo (evidencia dura del valor del modelo 3 km)
    mod_fa = f_mod["fire_alert"]
    gfs_fa = f_gfs["fire_alert"]
    mod_fr = f_mod["frost_alert"]
    gfs_fr = f_gfs["frost_alert"]
    mod_w8 = f_mod["strong_wind"]
    gfs_w8 = f_gfs["strong_wind"]

    fire_total_mod = int(mod_fa.sum())
    fire_missed_gfs = int((mod_fa & ~gfs_fa).sum())
    frost_total_mod = int(mod_fr.sum())
    frost_missed_gfs = int((mod_fr & ~gfs_fr).sum())
    frost_false_alarms_gfs = int((~mod_fr & gfs_fr).sum())
    wind8_total_mod = int(mod_w8.sum())
    wind8_missed_gfs = int((mod_w8 & ~gfs_w8).sum())

    delta_t = f_mod["t_c"] - f_gfs["t_c"]
    delta_w = f_mod["wind"] - f_gfs["wind"]

    counterfactual_audit = {
        "fire_px_hours_3km": fire_total_mod,
        "fire_px_hours_gfs": int(gfs_fa.sum()),
        "fire_omission_pct_gfs": round(100.0 * fire_missed_gfs / max(fire_total_mod, 1), 1)
        if fire_total_mod > 0
        else 0.0,
        "frost_px_hours_3km": frost_total_mod,
        "frost_px_hours_gfs": int(gfs_fr.sum()),
        "frost_omission_pct_gfs": round(100.0 * frost_missed_gfs / max(frost_total_mod, 1), 1)
        if frost_total_mod > 0
        else 0.0,
        "frost_false_alarms_eliminated": frost_false_alarms_gfs,
        "wind8_px_hours_3km": wind8_total_mod,
        "wind8_px_hours_gfs": int(gfs_w8.sum()),
        "wind8_omission_pct_gfs": round(100.0 * wind8_missed_gfs / max(wind8_total_mod, 1), 1)
        if wind8_total_mod > 0
        else 0.0,
        "max_abs_delta_t_c": round(float(np.abs(delta_t).max()), 1),
        "p95_abs_delta_t_c": round(float(np.percentile(np.abs(delta_t), 95)), 1),
        "max_wind_3km_ms": round(float(f_mod["wind"].max()), 1),
        "max_wind_gfs_ms": round(float(f_gfs["wind"].max()), 1),
    }

    # Evaluación por cada uno de los 18 distritos y quebradas SERNANP
    zone_reports = []
    for z in zones:
        r, c = z["row"], z["col"]
        fi_m = f_mod["fire_index"][:, r, c]
        fr_m = f_mod["frost_index"][:, r, c]
        fi_g = f_gfs["fire_index"][:, r, c]
        fr_g = f_gfs["frost_index"][:, r, c]
        tc_m = f_mod["t_c"][:, r, c]
        tc_g = f_gfs["t_c"][:, r, c]
        rh_m = f_mod["rh"][:, r, c]
        w_m = f_mod["wind"][:, r, c]
        w_g = f_gfs["wind"][:, r, c]
        u_m = f_mod["u"][:, r, c]
        v_m = f_mod["v"][:, r, c]
        wc_m = f_mod["wc_c"][:, r, c]

        h_fire_peak = int(np.argmax(fi_m))
        h_frost_peak = int(np.argmax(fr_m))
        peak_fire = float(fi_m[h_fire_peak])
        peak_frost = float(fr_m[h_frost_peak])
        peak_fire_gfs = float(fi_g[h_fire_peak])
        peak_frost_gfs = float(fr_g[h_frost_peak])

        # Dirección predominante en la hora pico de incendio
        bear_deg, bear_dir = wind_bearing_label(float(u_m[h_fire_peak]), float(v_m[h_fire_peak]))

        # Tipo de helada en hora pico
        is_black = bool(tc_m[h_frost_peak] <= 0.5 and rh_m[h_frost_peak] <= 55.0)
        frost_type = "Helada negra (seca)" if is_black else ("Helada blanca / escarcha" if tc_m[h_frost_peak] <= 0.5 else "Enfriamiento moderado")

        # Conteo de falsas alarmas GFS en este distrito
        gfs_false_frost_hrs = int(((tc_g <= 0.5) & (tc_m > 0.5)).sum())
        gfs_missed_fire_hrs = int(((fi_m >= 50.0) & (fi_g < 40.0)).sum())
        gfs_missed_frost_hrs = int(((tc_m <= 0.5) & (tc_g > 0.5)).sum())

        combined_priority = round(max(peak_fire, peak_frost) + 0.25 * min(peak_fire, peak_frost), 1)
        dominant = "INCENDIO" if peak_fire >= peak_frost else "HELADA"

        # Acción recomendada concreta para COER / SERNANP / Municipio
        if peak_fire >= 60.0:
            action = (
                f"Desplegar prevención en {z['name']} antes de {time_entries[h_fire_peak]['lima_label']} "
                f"(viento hacia {bear_dir} a {w_m[h_fire_peak]*3.6:.0f} km/h, RH {rh_m[h_fire_peak]:.0f}%). "
                f"Restringir quemas agrícolas y alistar {z['nearest_base']['name']}."
            )
        elif peak_frost >= 60.0:
            action = (
                f"Emitir alerta focalizada de {frost_type.lower()} para {time_entries[h_frost_peak]['lima_label']} "
                f"(T mín {tc_m[h_frost_peak]:.1f} °C, Wind Chill {wc_m[h_frost_peak]:.1f} °C). "
                f"Activar abrigo ganadero y protección de cultivos."
            )
        elif gfs_false_frost_hrs >= 4:
            action = (
                f"Sin helada crítica real (T mín 3 km: {tc_m.min():.1f} °C). "
                f"Se desestiman {gfs_false_frost_hrs} h de falsa alarma del pronóstico global GFS 27 km, "
                f"optimizando brigadas hacia zonas críticas."
            )
        else:
            action = (
                f"Monitoreo preventivo ordinario. Pico de viento {w_m.max()*3.6:.0f} km/h "
                f"y mínima térmica {tc_m.min():.1f} °C."
            )

        zone_reports.append(
            {
                **z,
                "dominant_hazard": dominant,
                "priority_score": combined_priority,
                "fire_peak": round(peak_fire, 1),
                "fire_peak_level": alert_level(peak_fire),
                "fire_peak_hour_idx": h_fire_peak,
                "fire_peak_lima": time_entries[h_fire_peak]["lima_label"],
                "fire_peak_gfs": round(peak_fire_gfs, 1),
                "fire_spread_dir": bear_dir,
                "fire_spread_deg": round(bear_deg, 1),
                "frost_peak": round(peak_frost, 1),
                "frost_peak_level": alert_level(peak_frost),
                "frost_peak_hour_idx": h_frost_peak,
                "frost_peak_lima": time_entries[h_frost_peak]["lima_label"],
                "frost_peak_gfs": round(peak_frost_gfs, 1),
                "frost_type": frost_type,
                "t_min_3km": round(float(tc_m.min()), 1),
                "t_min_gfs": round(float(tc_g.min()), 1),
                "t_max_3km": round(float(tc_m.max()), 1),
                "rh_min_3km": round(float(rh_m.min()), 1),
                "wind_max_3km_ms": round(float(w_m.max()), 1),
                "wind_max_gfs_ms": round(float(w_g.max()), 1),
                "wc_min_3km": round(float(wc_m.min()), 1),
                "gfs_false_frost_hrs": gfs_false_frost_hrs,
                "gfs_missed_fire_hrs": gfs_missed_fire_hrs,
                "gfs_missed_frost_hrs": gfs_missed_frost_hrs,
                "recommended_action": action,
                "series": {
                    "fire_3km": [round(float(x), 1) for x in fi_m],
                    "fire_gfs": [round(float(x), 1) for x in fi_g],
                    "frost_3km": [round(float(x), 1) for x in fr_m],
                    "frost_gfs": [round(float(x), 1) for x in fr_g],
                    "t_3km": [round(float(x), 1) for x in tc_m],
                    "t_gfs": [round(float(x), 1) for x in tc_g],
                    "rh_3km": [round(float(x), 1) for x in rh_m],
                    "wind_3km": [round(float(x), 1) for x in w_m],
                    "wind_gfs": [round(float(x), 1) for x in w_g],
                    "u_3km": [round(float(x), 2) for x in u_m],
                    "v_3km": [round(float(x), 2) for x in v_m],
                },
            }
        )

    zone_reports.sort(key=lambda x: x["priority_score"], reverse=True)

    # Empaquetamos grillas redondeadas (precisión 0.1 para JSON compacto y veloz en 3D)
    def pack(arr: np.ndarray, decimals: int = 1) -> list:
        return np.round(arr, decimals).tolist()

    return {
        "mode": mode,
        "model": model_meta,
        "grid": {
            "rows": int(dem.shape[0]),
            "cols": int(dem.shape[1]),
            "wrf_lats": np.round(static["wrf_lats"], 4).tolist(),
            "wrf_lons": np.round(static["wrf_lons"], 4).tolist(),
            "dem": np.round(dem, 1).tolist(),
            "dem_min": round(float(dem.min()), 1),
            "dem_max": round(float(dem.max()), 1),
        },
        "times": time_entries,
        "hourly_summary": hourly_summary,
        "counterfactual": counterfactual_audit,
        "zones": zone_reports,
        "bases": bases,
        "fields_3km": {
            "dual": pack(f_mod["dual_signed"], 1),
            "fire": pack(f_mod["fire_index"], 1),
            "frost": pack(f_mod["frost_index"], 1),
            "t_c": pack(f_mod["t_c"], 1),
            "rh": pack(f_mod["rh"], 1),
            "wind": pack(f_mod["wind"], 1),
            "u": pack(f_mod["u"], 2),
            "v": pack(f_mod["v"], 2),
        },
        "fields_gfs": {
            "dual": pack(f_gfs["dual_signed"], 1),
            "fire": pack(f_gfs["fire_index"], 1),
            "frost": pack(f_gfs["frost_index"], 1),
            "t_c": pack(f_gfs["t_c"], 1),
            "rh": pack(f_gfs["rh"], 1),
            "wind": pack(f_gfs["wind"], 1),
            "u": pack(f_gfs["u"], 2),
            "v": pack(f_gfs["v"], 2),
        },
    }


def simulate_wildfire_spread(
    payload: dict[str, Any],
    start_row: int,
    start_col: int,
    start_hour: int,
) -> dict[str, Any]:
    """
    Simulador físico acoplado de propagación de incendio forestal andino (+1h / +3h / +6h).
    Propaga un frente celular usando (U, V), gradiente topográfico ∇DEM (efecto Rothermel
    ladera arriba), humedad relativa RH y combustible vegetal (DEM <= 4,750 m),
    contrastando Modelo 3 km frente a GFS 27 km desde la misma ignición.
    """
    grid = payload["grid"]
    rows = int(grid["rows"])
    cols = int(grid["cols"])
    dem = np.asarray(grid["dem"], dtype=np.float32)
    lats = grid["wrf_lats"]
    lons = grid["wrf_lons"]

    r0 = max(0, min(rows - 1, int(start_row)))
    c0 = max(0, min(cols - 1, int(start_col)))
    n_hours = len(payload["times"])
    h0 = max(0, min(n_hours - 1, int(start_hour)))

    f3 = payload["fields_3km"]
    fg = payload["fields_gfs"]

    neighbors = [
        (1, 0, 0.0, 1.0, 1.0),
        (-1, 0, 0.0, -1.0, 1.0),
        (0, 1, 1.0, 0.0, 1.0),
        (0, -1, -1.0, 0.0, 1.0),
        (1, 1, 0.7071, 0.7071, 1.4142),
        (1, -1, -0.7071, 0.7071, 1.4142),
        (-1, 1, 0.7071, -0.7071, 1.4142),
        (-1, -1, -0.7071, -0.7071, 1.4142),
    ]

    def _run_advection(fields: dict[str, Any]) -> dict[str, Any]:
        burn = np.zeros((rows, cols), dtype=np.float32)
        arrival = np.full((rows, cols), -1, dtype=np.int16)
        burn[r0, c0] = 1.0
        arrival[r0, c0] = 0

        snapshots: dict[int, dict[str, Any]] = {}
        substeps_per_hour = 6

        for hr in range(1, 7):
            h_idx = min(n_hours - 1, h0 + hr - 1)
            u_grid = np.asarray(fields["u"][h_idx], dtype=np.float32)
            v_grid = np.asarray(fields["v"][h_idx], dtype=np.float32)
            rh_grid = np.asarray(fields["rh"][h_idx], dtype=np.float32)
            fi_grid = np.asarray(fields["fire"][h_idx], dtype=np.float32)

            for _ in range(substeps_per_hour):
                active_r, active_c = np.where(burn >= 0.42)
                if len(active_r) == 0:
                    break
                next_burn = burn.copy()
                for ar, ac in zip(active_r.tolist(), active_c.tolist()):
                    u_loc = float(u_grid[ar, ac])
                    v_loc = float(v_grid[ar, ac])
                    w_loc = float(np.hypot(u_loc, v_loc))
                    src_int = float(burn[ar, ac])
                    elev_src = float(dem[ar, ac])

                    for dr, dc, ux, uy, dist in neighbors:
                        nr = ar + dr
                        nc = ac + dc
                        if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                            continue
                        if next_burn[nr, nc] >= 0.99:
                            continue
                        elev_dst = float(dem[nr, nc])
                        fuel = float(np.clip((4750.0 - elev_dst) / 350.0, 0.0, 1.0))
                        if fuel <= 0.05:
                            continue

                        # Alineación del viento (U, V) + efecto pendiente Rothermel ladera arriba
                        w_push = max(0.0, u_loc * ux + v_loc * uy)
                        slope = (elev_dst - elev_src) / (3000.0 * dist)
                        slope_fac = max(0.55, min(2.15, 1.0 + 3.4 * max(0.0, slope)))

                        rh_dst = float(rh_grid[nr, nc])
                        fi_dst = float(fi_grid[nr, nc])
                        dry_fac = float(np.clip((64.0 - rh_dst) / 46.0, 0.06, 1.0))
                        fi_fac = 0.22 + 0.78 * float(np.clip(fi_dst / 100.0, 0.0, 1.0))

                        # Velocidad normalizada por sub-paso de 10 minutos (calibrada a 1–3 celdas / 6 h en vientos fuertes)
                        inc = (
                            (0.011 + 0.019 * w_push + 0.004 * w_loc)
                            * slope_fac
                            * dry_fac
                            * fi_fac
                            * fuel
                            * src_int
                            / dist
                        )
                        if inc > 0.004:
                            val = min(1.0, float(next_burn[nr, nc]) + inc)
                            next_burn[nr, nc] = val
                            if val >= 0.35 and arrival[nr, nc] < 0:
                                arrival[nr, nc] = hr
                burn = next_burn

            if hr in (1, 3, 6):
                mask = burn >= 0.35
                rr, cc = np.where(mask)
                cells = [
                    {
                        "r": int(ri),
                        "c": int(ci),
                        "intensity": round(float(burn[ri, ci]), 2),
                        "hr": int(arrival[ri, ci]) if arrival[ri, ci] >= 0 else hr,
                    }
                    for ri, ci in zip(rr.tolist(), cc.tolist())
                ]
                # Área efectiva realista dentro de la envolvente 3 km (~160 ha/celda activa)
                est_ha = round(float(burn[mask].sum()) * 165.0)
                snapshots[hr] = {
                    "cells": cells,
                    "cell_count": len(cells),
                    "est_hectares": max(45, est_ha),
                }

        return snapshots

    sim_3km = _run_advection(f3)
    sim_gfs = _run_advection(fg)

    # Condiciones en el punto de ignición
    u_ig = float(f3["u"][h0][r0][c0])
    v_ig = float(f3["v"][h0][r0][c0])
    w_ig = float(np.hypot(u_ig, v_ig))
    bear_deg, bear_dir = wind_bearing_label(u_ig, v_ig)
    t_ig = float(f3["t_c"][h0][r0][c0])
    rh_ig = float(f3["rh"][h0][r0][c0])
    fi_ig = float(f3["fire"][h0][r0][c0])
    elev_ig = float(dem[r0, c0])
    lat_ig = float(lats[r0])
    lon_ig = float(lons[c0])

    # Zonas amenazadas dentro de 1.5 celdas del frente a +6h
    burn_coords_6h = [(cell["r"], cell["c"]) for cell in sim_3km[6]["cells"]]
    threatened = []
    for z in payload["zones"]:
        zr, zc = int(z["row"]), int(z["col"])
        min_d = min((np.hypot(zr - br, zc - bc) for br, bc in burn_coords_6h), default=99.0)
        if min_d <= 1.8:
            threatened.append(
                {
                    "id": z["id"],
                    "name": z["name"],
                    "dem_m": z["dem_m"],
                    "dist_km": round(float(min_d) * 3.0, 1),
                }
            )
    threatened.sort(key=lambda x: x["dist_km"])

    # Base COER / SERNANP / Bomberos más cercana al foco de ignición
    def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r_earth = 6371.0
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp = np.radians(lat2 - lat1)
        dl = np.radians(lon2 - lon1)
        a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
        return float(2.0 * r_earth * np.arcsin(np.sqrt(a)))

    best_base = None
    best_dist = 1e9
    for b in payload["bases"]:
        d_km = _haversine_km(lat_ig, lon_ig, float(b["lat"]), float(b["lon"]))
        if d_km < best_dist:
            best_dist = d_km
            best_base = b

    eta_min = max(8, int(round((best_dist * 1.35 / 38.0) * 60.0 + 7.0))) if best_base else 30

    # Zona más cercana para etiquetar la ignición
    nearest_zone = min(
        payload["zones"],
        key=lambda z: np.hypot(int(z["row"]) - r0, int(z["col"]) - c0),
    )

    return {
        "ignition": {
            "row": r0,
            "col": c0,
            "lat": round(lat_ig, 4),
            "lon": round(lon_ig, 4),
            "dem_m": round(elev_ig, 0),
            "hour_idx": h0,
            "lima_label": payload["times"][h0]["lima_label"],
            "nearest_zone": nearest_zone["name"],
            "t_c": round(t_ig, 1),
            "rh": round(rh_ig, 1),
            "wind_ms": round(w_ig, 1),
            "ifia": round(fi_ig, 1),
            "spread_dir": bear_dir,
            "spread_deg": round(bear_deg, 1),
        },
        "horizons": {
            "h1": {"model_3km": sim_3km[1], "gfs_27km": sim_gfs[1]},
            "h3": {"model_3km": sim_3km[3], "gfs_27km": sim_gfs[3]},
            "h6": {"model_3km": sim_3km[6], "gfs_27km": sim_gfs[6]},
        },
        "dispatch": {
            "base": best_base,
            "distance_km": round(best_dist, 1),
            "eta_min": eta_min,
            "threatened_zones": threatened[:4],
        },
    }
