"""Suite de verificación automatizada para KallpaCOER 3D."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.copilot import answer_copilot, build_coer_bulletin
from app.model_adapter import ModelService, interpolate_gfs_to_wrf, load_static
from app.physics_engine import build_operational_payload, compute_hazard_fields
from app.server import app
from app.zones_ancash import bind_bases_to_grid, bind_zones_to_grid


def test_static_and_zones_in_bounds():
    static = load_static()
    assert static["dem"].shape == (70, 35)
    zones = bind_zones_to_grid(static)
    bases = bind_bases_to_grid(static)
    assert len(zones) == 18
    assert len(bases) >= 8
    for z in zones:
        assert 0 <= z["row"] < 70
        assert 0 <= z["col"] < 35
        assert 100.0 <= z["dem_m"] <= 5900.0
        assert z["nearest_base"]["distance_km"] >= 0.0


def test_physics_engine_detects_dry_wind_fire_and_frost():
    static = load_static()
    dem = static["dem"]
    # 2 horas sintéticas extremas: h0 = tarde seca ventosa, h1 = madrugada fría seca
    Y = np.zeros((2, 70, 35, 4), dtype=np.float32)
    # h0: RH=18%, T=20 C (293.15 K), U=7, V=5 -> W=8.6 m/s
    Y[0, ..., 0] = 18.0
    Y[0, ..., 1] = 293.15
    Y[0, ..., 2] = 7.0
    Y[0, ..., 3] = 5.0
    # h1: RH=40%, T=-3 C (270.15 K), U=3, V=2
    Y[1, ..., 0] = 40.0
    Y[1, ..., 1] = 270.15
    Y[1, ..., 2] = 3.0
    Y[1, ..., 3] = 2.0

    fields = compute_hazard_fields(Y, dem)
    assert fields["fire_index"][0].max() >= 65.0
    assert fields["frost_index"][1].max() >= 75.0
    assert fields["black_frost"][1].sum() > 100
    # Cumbres glaciares > 4850 m deben estar enmascaradas en fuel_mask
    glacier = dem > 4900.0
    if glacier.any():
        assert fields["fire_index"][0, glacier].max() < 1.0


def test_model_adapter_inference_and_payload():
    svc = ModelService()
    X_hist, times_hist, src = svc.fetch_gfs(mode="historical", start_date="2024-06-24", end_date="2024-06-25")
    assert X_hist.ndim == 4 and X_hist.shape[1:] == (17, 13, 4)
    Y_mod, Y_gfs, elapsed_ms = svc.predict(X_hist[:12], times_hist[:12])
    assert Y_mod.shape == (12, 70, 35, 4)
    assert Y_gfs.shape == (12, 70, 35, 4)
    assert np.isfinite(Y_mod).all()
    assert Y_mod[..., 0].min() >= 0.0 and Y_mod[..., 0].max() <= 100.0
    assert elapsed_ms >= 0.0

    payload = build_operational_payload(Y_mod, Y_gfs, times_hist[:12], svc.static, svc.meta, mode="historical")
    assert len(payload["zones"]) == 18
    assert "fire_omission_pct_gfs" in payload["counterfactual"]

    ans = answer_copilot("¿Dónde desplegar brigadas contra incendios?", payload)
    assert len(ans["answer"]) > 40
    assert len(ans["tools_used"]) >= 1

    bul = build_coer_bulletin(payload)
    assert "BOLETÍN OPERATIVO DE ALERTA DUAL" in bul


def test_fastapi_endpoints():
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "kallpacoer" in r_root.text.lower()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_hist = client.get("/api/forecast?mode=historical&start_date=2024-06-24&end_date=2024-06-25")
    assert r_hist.status_code == 200
    data = r_hist.json()
    assert data["grid"]["rows"] == 70
    assert data["grid"]["cols"] == 35
    assert len(data["times"]) >= 24

    r_cop = client.post(
        "/api/copilot",
        json={"question": "Compara contra GFS 27 km", "mode": "historical", "start_date": "2024-06-24", "end_date": "2024-06-25"},
    )
    assert r_cop.status_code == 200
    assert "GFS" in r_cop.json()["answer"]

    r_bul = client.get("/api/bulletin?mode=historical&start_date=2024-06-24&end_date=2024-06-25")
    assert r_bul.status_code == 200
    assert "KALLPACOER 3D" in r_bul.text


def test_app_dashboard_and_landing_snapshot():
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "kallpacoer" in r_root.text.lower()
    assert "Newsreader" in r_root.text
    assert "Archivo" in r_root.text
    assert "01 / 12" in r_root.text
    assert 'data-chapter="11"' in r_root.text
    for member in (
        "Matias Dario Huerta Cruz",
        "Verennise Mary Quispitongo León",
        "Paola Andrea Centeno Bazan",
        "César Alejandro Aarón Apcho Meneses",
    ):
        assert member in r_root.text

    r_app = client.get("/app")
    assert r_app.status_code == 200
    assert "KALLPACOER" in r_app.text
    assert 'href="/"' in r_app.text
    assert 'data-theme="light"' in r_app.text
    assert 'id="btn-theme-toggle"' in r_app.text
    assert "/static/app.js" in r_app.text
    assert "/static/vendor/lenis.mjs" in r_app.text
    assert "/static/vendor/lenis.css" in r_app.text
    assert "Archivo" in r_app.text
    assert "Space+Grotesk" in r_app.text
    for section_label in ("Sectores", "Simulador", "Contraste", "Asistente"):
        assert section_label in r_app.text
    # Opción A aprobada: Quechua retirado de la UI del laboratorio (endpoint backend sigue activo)
    assert "Quechua" not in r_app.text

    r_lenis = client.get("/static/vendor/lenis.mjs")
    assert r_lenis.status_code == 200
    assert len(r_lenis.content) > 1000

    r_styles = client.get("/static/styles.css")
    assert r_styles.status_code == 200
    assert "Archivo Black" in r_styles.text
    assert "Space Grotesk" in r_styles.text
    assert "#f8f8fa" in r_styles.text
    assert "#060608" in r_styles.text
    assert 'data-theme="light"' in r_styles.text
    assert 'data-theme="dark"' in r_styles.text
    assert "--bg-canvas" in r_styles.text
    assert "--accent-gold" in r_styles.text

    # Nuevo Simulador 3D de propagación de incendios (+1h / +3h / +6h)
    r_sim = client.post(
        "/api/simulate-fire",
        json={
            "row": 44,
            "col": 14,
            "hour_idx": 16,
            "mode": "historical",
            "hours": 48,
            "start_date": "2024-06-24",
            "end_date": "2024-06-25",
        },
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["ignition"]["row"] == 44 and sim["ignition"]["col"] == 14
    assert sim["horizons"]["h6"]["model_3km"]["est_hectares"] >= 45
    assert sim["dispatch"]["eta_min"] >= 8

    # Nueva Alerta Bilingüe Español + Quechua Ancashino
    r_bi = client.get("/api/alert-bilingual?zone_id=pnh_llanganuco&mode=historical&start_date=2024-06-24&end_date=2024-06-25")
    assert r_bi.status_code == 200
    bi = r_bi.json()
    assert "WILLAKUY" in bi["quechua_ancash"]
    assert len(bi["spanish"]) > 30
    assert len(bi["voice_script"]) > 20

    # Exportación CSV y GeoJSON
    r_csv = client.get("/api/export?format=csv&mode=historical&start_date=2024-06-24&end_date=2024-06-25")
    assert r_csv.status_code == 200
    assert "fire_peak_3km" in r_csv.text
    assert len(r_csv.text.strip().splitlines()) == 19  # header + 18 zonas

    r_geo = client.get("/api/export?format=geojson&mode=historical&start_date=2024-06-24&end_date=2024-06-25")
    assert r_geo.status_code == 200
    geo = r_geo.json()
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) == 18

    r_snap = client.get("/api/landing-snapshot")
    assert r_snap.status_code == 200
    snap = r_snap.json()

    expected_top_keys = {
        "model",
        "grid",
        "counterfactual",
        "fire_peak",
        "frost_peak",
        "landmarks",
        "bases",
        "team",
    }
    assert expected_top_keys.issubset(snap.keys())

    grid = snap["grid"]
    assert grid["rows"] == 70
    assert grid["cols"] == 35
    assert len(grid["dem"]) == 70 and len(grid["dem"][0]) == 35

    fire_peak = snap["fire_peak"]
    for key in (
        "lima_label",
        "fire_3km",
        "fire_gfs",
        "dual_3km",
        "dual_gfs",
        "t_3km",
        "t_gfs",
        "u_3km",
        "v_3km",
        "u_gfs",
        "v_gfs",
        "wind_max_3km",
        "rh_min_3km",
    ):
        assert key in fire_peak
    assert len(fire_peak["fire_3km"]) == 70 and len(fire_peak["fire_3km"][0]) == 35
    assert len(fire_peak["u_3km"]) == 70 and len(fire_peak["v_gfs"][0]) == 35

    frost_peak = snap["frost_peak"]
    for key in (
        "lima_label",
        "frost_3km",
        "frost_gfs",
        "dual_3km",
        "dual_gfs",
        "t_3km",
        "t_gfs",
        "t_min_3km",
    ):
        assert key in frost_peak
    assert len(frost_peak["frost_3km"]) == 70 and len(frost_peak["frost_3km"][0]) == 35

    landmarks = snap["landmarks"]
    assert len(landmarks) == 8
    landmark_ids = [lm["id"] for lm in landmarks]
    assert landmark_ids == [
        "huascaran",
        "alpamayo",
        "pastoruri",
        "pnh_llanganuco",
        "pnh_quilcayhuanca",
        "huaraz",
        "chacas",
        "caraz",
    ]
    for lm in landmarks:
        assert 0 <= lm["row"] < 70
        assert 0 <= lm["col"] < 35
        assert isinstance(lm["dem_m"], float)

    assert len(snap["bases"]) >= 8
    assert snap["team"]["name"] == "IAlaMichi"
    assert snap["team"]["members"] == [
        "Matias Dario Huerta Cruz",
        "Verennise Mary Quispitongo León",
        "Paola Andrea Centeno Bazan",
        "César Alejandro Aarón Apcho Meneses",
    ]

    # Second call should serve from in-memory cache immediately
    r_snap_cached = client.get("/api/landing-snapshot")
    assert r_snap_cached.status_code == 200
    assert r_snap_cached.json()["team"] == snap["team"]
