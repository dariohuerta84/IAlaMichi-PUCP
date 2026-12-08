"""
Servidor FastAPI del producto KallpaCOER 3D (Equipo IAlaMichi — Hackathon IA PUCP 2026).

Sirve:
  - Landing 3D cinematográfica de la Cordillera Blanca en `/`
  - Centro de Mando Operativo 3D (Three.js offline) en `/app`
  - Snapshot pre-cacheado de estación seca para la landing en `/api/landing-snapshot`
  - API REST de pronóstico downscaled 3 km (en vivo Open-Meteo e histórico) + auditoría GFS 27 km
  - Copiloto operativo COER / SERNANP y descarga de Boletín Oficial
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.copilot import answer_copilot, build_bilingual_alert, build_coer_bulletin
from app.model_adapter import ModelService
from app.physics_engine import build_operational_payload, simulate_wildfire_spread

STATIC_DIR = Path(__file__).resolve().parent / "static"

TEAM_INFO: dict[str, Any] = {
    "name": "IAlaMichi",
    "members": [
        "Matias Dario Huerta Cruz",
        "Verennise Mary Quispitongo León",
        "Paola Andrea Centeno Bazan",
        "César Alejandro Aarón Apcho Meneses",
    ],
}

app = FastAPI(
    title="KallpaCOER 3D · Centro de Mando Dual (3 km)",
    description="Downscaling climático 3 km para alertas duales de incendios forestales y heladas en Áncash.",
    version="1.0.0",
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def _no_stale_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/app") or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

_service: ModelService | None = None
_payload_cache: dict[str, dict[str, Any]] = {}
_landing_snapshot_cache: dict[str, Any] | None = None
_landing_snapshot_json: bytes | None = None
_landing_snapshot_gzip: bytes | None = None


def get_service() -> ModelService:
    global _service
    if _service is None:
        _service = ModelService()
    return _service


def _compute_or_get_payload(
    mode: str,
    hours: int,
    start_date: str | None,
    end_date: str | None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    key = f"{mode}:{hours}:{start_date or ''}:{end_date or ''}"
    if not force_refresh and key in _payload_cache:
        return _payload_cache[key]

    svc = get_service()
    X_gfs, times, gfs_source = svc.fetch_gfs(
        mode=mode, hours=hours, start_date=start_date, end_date=end_date
    )
    Y_model, Y_gfs, elapsed_ms = svc.predict(X_gfs, times)

    meta = {
        **svc.meta,
        "inference_ms": round(elapsed_ms, 1),
        "inference_24h_ms": round(elapsed_ms * (24.0 / max(len(times), 1)), 1),
    }
    payload = build_operational_payload(
        Y_model=Y_model,
        Y_gfs=Y_gfs,
        times=times,
        static=svc.static,
        model_meta=meta,
        mode=mode,
    )
    payload["gfs_source"] = gfs_source
    _payload_cache[key] = payload
    return payload


def _get_landing_snapshot() -> tuple[dict[str, Any], bytes, bytes]:
    global _landing_snapshot_cache, _landing_snapshot_json, _landing_snapshot_gzip
    if (
        _landing_snapshot_cache is not None
        and _landing_snapshot_json is not None
        and _landing_snapshot_gzip is not None
    ):
        return _landing_snapshot_cache, _landing_snapshot_json, _landing_snapshot_gzip

    payload = _compute_or_get_payload("historical", 48, "2024-06-24", "2024-06-25")
    summary = payload["hourly_summary"]
    fire_entry = max(summary, key=lambda h: (h["fire_p95"], h["mod_fire_cells"]))
    frost_entry = max(summary, key=lambda h: (h["frost_p95"], h["mod_frost_cells"]))
    hf = int(fire_entry["index"])
    hc = int(frost_entry["index"])

    f3 = payload["fields_3km"]
    fg = payload["fields_gfs"]
    dem = get_service().static["dem"]

    landmarks = [
        {"id": "huascaran", "name": "HUASCARÁN", "elev_label": "6,768 M", "row": 42, "col": 16, "dem_m": float(dem[42, 16]), "kind": "peak"},
        {"id": "alpamayo", "name": "ALPAMAYO", "elev_label": "5,947 M", "row": 51, "col": 14, "dem_m": float(dem[51, 14]), "kind": "peak"},
        {"id": "pastoruri", "name": "PASTORURI", "elev_label": "5,240 M", "row": 12, "col": 31, "dem_m": float(dem[12, 31]), "kind": "peak"},
        {"id": "pnh_llanganuco", "name": "LLANGANUCO", "elev_label": "4,208 M", "row": 44, "col": 14, "dem_m": float(dem[44, 14]), "kind": "pnh"},
        {"id": "pnh_quilcayhuanca", "name": "QUILCAYHUANCA", "elev_label": "4,463 M", "row": 29, "col": 24, "dem_m": float(dem[29, 24]), "kind": "pnh"},
        {"id": "huaraz", "name": "HUARAZ · COER", "elev_label": "3,187 M", "row": 27, "col": 18, "dem_m": float(dem[27, 18]), "kind": "city"},
        {"id": "chacas", "name": "CHACAS", "elev_label": "3,347 M", "row": 41, "col": 24, "dem_m": float(dem[41, 24]), "kind": "city"},
        {"id": "caraz", "name": "CARAZ", "elev_label": "2,293 M", "row": 45, "col": 8, "dem_m": float(dem[45, 8]), "kind": "city"},
    ]

    snapshot: dict[str, Any] = {
        "model": payload["model"],
        "grid": payload["grid"],
        "counterfactual": payload["counterfactual"],
        "fire_peak": {
            "lima_label": fire_entry["lima_label"],
            "fire_3km": f3["fire"][hf],
            "fire_gfs": fg["fire"][hf],
            "dual_3km": f3["dual"][hf],
            "dual_gfs": fg["dual"][hf],
            "t_3km": f3["t_c"][hf],
            "t_gfs": fg["t_c"][hf],
            "u_3km": f3["u"][hf],
            "v_3km": f3["v"][hf],
            "u_gfs": fg["u"][hf],
            "v_gfs": fg["v"][hf],
            "wind_max_3km": fire_entry["wind_max"],
            "rh_min_3km": fire_entry["rh_min"],
        },
        "frost_peak": {
            "lima_label": frost_entry["lima_label"],
            "frost_3km": f3["frost"][hc],
            "frost_gfs": fg["frost"][hc],
            "dual_3km": f3["dual"][hc],
            "dual_gfs": fg["dual"][hc],
            "t_3km": f3["t_c"][hc],
            "t_gfs": fg["t_c"][hc],
            "t_min_3km": frost_entry["t_min_c"],
        },
        "landmarks": landmarks,
        "bases": payload["bases"],
        "team": TEAM_INFO,
        "tech_metrics": {
            "lapse_rate_c_km": -4.14,
            "spinup_00utc_ru": 0.968,
            "spinup_grad_ratio": 8.4,
            "grid_cells_3km": 2450,
            "grid_cells_gfs": 221,
            "zones_count": len(payload["zones"]),
            "bases_count": len(payload["bases"]),
        },
    }

    raw_json = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gz_json = gzip.compress(raw_json, compresslevel=6)
    _landing_snapshot_cache = snapshot
    _landing_snapshot_json = raw_json
    _landing_snapshot_gzip = gz_json
    return snapshot, raw_json, gz_json


class CopilotRequest(BaseModel):
    question: str
    mode: str = "live"
    hours: int = 48
    start_date: str | None = None
    end_date: str | None = None
    selected_zone_id: str | None = None


class SimulateFireRequest(BaseModel):
    row: int
    col: int
    hour_idx: int = 0
    mode: str = "live"
    hours: int = 48
    start_date: str | None = None
    end_date: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {"status": "ok", "model": svc.meta}


@app.get("/api/landing-snapshot")
def get_landing_snapshot(request: Request) -> Response:
    try:
        _, raw_json, gz_json = _get_landing_snapshot()
        accept_enc = request.headers.get("accept-encoding", "").lower()
        if "gzip" in accept_enc:
            return Response(
                content=gz_json,
                media_type="application/json",
                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
            )
        return Response(
            content=raw_json,
            media_type="application/json",
            headers={"Vary": "Accept-Encoding"},
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/forecast")
def get_forecast(
    mode: str = Query("live", pattern="^(live|historical)$"),
    hours: int = Query(48, ge=12, le=96),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
    refresh: bool = Query(False),
) -> dict[str, Any]:
    try:
        return _compute_or_get_payload(mode, hours, start_date, end_date, force_refresh=refresh)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/copilot")
def post_copilot(req: CopilotRequest) -> dict[str, Any]:
    try:
        payload = _compute_or_get_payload(req.mode, req.hours, req.start_date, req.end_date)
        return answer_copilot(req.question, payload, selected_zone_id=req.selected_zone_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/bulletin", response_class=PlainTextResponse)
def get_bulletin(
    mode: str = Query("live", pattern="^(live|historical)$"),
    hours: int = Query(48, ge=12, le=96),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
) -> PlainTextResponse:
    try:
        payload = _compute_or_get_payload(mode, hours, start_date, end_date)
        text = build_coer_bulletin(payload)
        fname = f"boletin_kallpacoer_{mode}.txt"
        return PlainTextResponse(
            content=text,
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/simulate-fire")
def post_simulate_fire(req: SimulateFireRequest) -> dict[str, Any]:
    try:
        payload = _compute_or_get_payload(req.mode, req.hours, req.start_date, req.end_date)
        return simulate_wildfire_spread(
            payload=payload,
            start_row=req.row,
            start_col=req.col,
            start_hour=req.hour_idx,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/alert-bilingual")
def get_alert_bilingual(
    zone_id: str | None = Query(None),
    mode: str = Query("live", pattern="^(live|historical)$"),
    hours: int = Query(48, ge=12, le=96),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
) -> dict[str, Any]:
    try:
        payload = _compute_or_get_payload(mode, hours, start_date, end_date)
        zones = payload["zones"]
        zone = next((z for z in zones if z["id"] == zone_id), zones[0]) if zone_id else zones[0]
        return build_bilingual_alert(zone, payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/export")
def get_export(
    format: str = Query("csv", pattern="^(csv|geojson)$"),
    mode: str = Query("live", pattern="^(live|historical)$"),
    hours: int = Query(48, ge=12, le=96),
    start_date: str | None = Query(None),
    end_date: str | None = Query(None),
) -> Response:
    try:
        payload = _compute_or_get_payload(mode, hours, start_date, end_date)
        zones = payload["zones"]
        if format == "csv":
            header = (
                "id,name,province,sector_type,lat,lon,dem_m,dominant_hazard,priority_score,"
                "fire_peak_3km,fire_peak_gfs,fire_spread_dir,wind_max_3km_ms,wind_max_gfs_ms,"
                "rh_min_3km,frost_peak_3km,frost_type,t_min_3km_c,t_min_gfs_c,"
                "gfs_false_frost_hrs,nearest_base,base_distance_km"
            )
            rows_csv = [header]
            for z in zones:
                safe_name = str(z["name"]).replace('"', '""')
                safe_base = str(z["nearest_base"]["name"]).replace('"', '""')
                rows_csv.append(
                    f'{z["id"]},"{safe_name}","{z["province"]}","{z["sector_type"]}",'
                    f'{z["lat"]},{z["lon"]},{z["dem_m"]},{z["dominant_hazard"]},{z["priority_score"]},'
                    f'{z["fire_peak"]},{z["fire_peak_gfs"]},{z["fire_spread_dir"]},'
                    f'{z["wind_max_3km_ms"]},{z["wind_max_gfs_ms"]},{z["rh_min_3km"]},'
                    f'{z["frost_peak"]},"{z["frost_type"]}",{z["t_min_3km"]},{z["t_min_gfs"]},'
                    f'{z["gfs_false_frost_hrs"]},"{safe_base}",{z["nearest_base"]["distance_km"]}'
                )
            return PlainTextResponse(
                content="\n".join(rows_csv) + "\n",
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="kallpacoer_3km_{mode}.csv"'},
            )

        features = []
        for z in zones:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [z["lon"], z["lat"], z["dem_m"]]},
                    "properties": {
                        "id": z["id"],
                        "name": z["name"],
                        "province": z["province"],
                        "dem_m": z["dem_m"],
                        "dominant_hazard": z["dominant_hazard"],
                        "priority_score": z["priority_score"],
                        "fire_peak_3km": z["fire_peak"],
                        "fire_peak_gfs": z["fire_peak_gfs"],
                        "fire_spread_dir": z["fire_spread_dir"],
                        "frost_peak_3km": z["frost_peak"],
                        "frost_type": z["frost_type"],
                        "t_min_3km_c": z["t_min_3km"],
                        "t_min_gfs_c": z["t_min_gfs"],
                        "wind_max_3km_ms": z["wind_max_3km_ms"],
                        "rh_min_3km": z["rh_min_3km"],
                        "gfs_false_frost_hrs": z["gfs_false_frost_hrs"],
                        "nearest_base": z["nearest_base"]["name"],
                        "base_distance_km": z["nearest_base"]["distance_km"],
                    },
                }
            )
        fc = {
            "type": "FeatureCollection",
            "metadata": {
                "product": "KallpaCOER 3D",
                "team": TEAM_INFO["name"],
                "mode": mode,
                "model": payload["model"].get("architecture"),
            },
            "features": features,
        }
        return JSONResponse(
            content=fc,
            headers={"Content-Disposition": f'attachment; filename="kallpacoer_3km_{mode}.geojson"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/app")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")
