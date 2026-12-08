"""
Plug-and-play KallpaCOER 3D (`app/model_adapter.py`) adapter for `modelo_colab_pro.pt`.

Once Colab Pro finishes training and `train/colab_autoresearch/outputs/modelo_colab_pro.pt`
is downloaded, copy:
  - `train/colab_autoresearch/outputs/modelo_colab_pro.pt` -> `models/modelo.pt`
  - `train/colab_autoresearch/adapter_colab_pro.py`        -> `models/custom_model.py`
and `app/model_adapter.py` will automatically serve the exact Kaggle-winning ensemble!
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train.colab_autoresearch.autoresearch_colab import (
    FeatureNormalizer,
    PerHourPhysicsRidge,
    Specialist00ZRidge,
    SubgridAnalogRefiner,
    TrainConfig,
    XGBoostGPUDownscaler,
    build_feature_bundle,
    build_model,
    predict_neural,
)

try:
    import xgboost as xgb

    HAS_XGB = True
except Exception:
    HAS_XGB = False

ARCH_NAME = "KallpaCOER AutoResearch Multi-Paradigm Ensemble (Colab Pro)"


def load_model(weights_path: str, static: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    recipe = ckpt["recipe"]
    norm = FeatureNormalizer.from_state_dict(ckpt["normalizer"])

    # Probe shapes cleanly with a 1-frame dummy bundle
    dummy_x = np.zeros((1, 17, 13, 4), dtype=np.float32)
    dummy_t = np.array(["2024070200"])
    probe = build_feature_bundle(
        dummy_x, dummy_t, static,
        window_mode=recipe["window_mode"],
        use_diurnal_ctx=recipe.get("use_diurnal_ctx", False),
    )

    neural_by_arch: dict[str, list[torch.nn.Module]] = {}
    for entry in ckpt["neural_models"]:
        arch = entry["arch"]
        cfg = TrainConfig(**{**recipe, "arch": arch, "width": entry["width"], "depth": entry["depth"], "split_heads": entry["split_heads"]})
        net = build_model(
            cfg,
            probe["coarse"].shape[1],
            probe["fine"].shape[1],
            probe["synoptic"].shape[1],
            probe["n_lags"],
            probe["grid"],
            probe["static_feats"],
        )
        sd = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in entry["state_fp16"].items()}
        net.load_state_dict(sd)
        net.to(device).eval()
        neural_by_arch.setdefault(arch, []).append(net)

    ridge = PerHourPhysicsRidge()
    ridge.weights = {int(k): np.asarray(v, dtype=np.float32) for k, v in ckpt["ridge_weights"].items()}

    spec00 = Specialist00ZRidge()
    spec00.W = np.asarray(ckpt["spec00_W"], dtype=np.float32)

    analog = SubgridAnalogRefiner(k=int(ckpt["analog_db"]["k"]))
    analog.an = ckpt["analog_db"]["an"]
    analog.hrs = ckpt["analog_db"]["hrs"]
    analog.fine_resid = ckpt["analog_db"]["fine_resid"]
    analog.am = ckpt["analog_db"]["am"]
    analog.asd = ckpt["analog_db"]["asd"]

    xgb_model = None
    if HAS_XGB and ckpt.get("xgb_boosters_json"):
        xgb_model = XGBoostGPUDownscaler(device_str="cuda" if device.type == "cuda" else "cpu")
        xgb_model.models = []
        with tempfile.TemporaryDirectory() as td:
            for i, js in enumerate(ckpt["xgb_boosters_json"]):
                p = Path(td) / f"xgb_{i}.json"
                p.write_text(js, encoding="utf-8")
                m = xgb.XGBRegressor()
                m.load_model(str(p))
                xgb_model.models.append(m)

    return {
        "recipe": recipe,
        "model_names": ckpt["model_names"],
        "neural_by_arch": neural_by_arch,
        "norm": norm,
        "ridge": ridge,
        "spec00": spec00,
        "analog": analog,
        "xgb": xgb_model,
        "w_n0": np.asarray(ckpt["w_n0"], dtype=np.float64),
        "w_00": np.asarray(ckpt["w_00"], dtype=np.float64),
        "analog_alpha": np.asarray(ckpt["analog_alpha"], dtype=np.float64),
    }


def predict(
    model_obj: dict[str, Any],
    X_gfs: np.ndarray,
    times: np.ndarray,
    static: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    recipe = model_obj["recipe"]
    bundle = build_feature_bundle(
        X_gfs, np.asarray(times).astype(str), static,
        window_mode=recipe["window_mode"],
        use_diurnal_ctx=recipe.get("use_diurnal_ctx", False),
    )
    norm = model_obj["norm"]
    data_t = norm.transform(bundle, half_inputs=True)

    preds: dict[str, np.ndarray] = {}
    for arch, nets in model_obj["neural_by_arch"].items():
        preds[arch] = np.mean([predict_neural(n, data_t, norm.resid_sd, device) for n in nets], axis=0).astype(np.float32)

    preds["physics_ridge"] = model_obj["ridge"].predict(bundle)
    if "xgb_gpu" in model_obj["model_names"] and model_obj["xgb"] is not None:
        preds["xgb_gpu"] = model_obj["xgb"].predict(bundle, norm)

    hrs = bundle["hours"]
    m0 = hrs == 0
    w_n0 = model_obj["w_n0"]
    w_00 = model_obj["w_00"]
    out = np.zeros((len(hrs), 70, 35, 4), dtype=np.float64)

    for mi, mname in enumerate(model_obj["model_names"]):
        if mname not in preds:
            continue
        if np.any(~m0):
            out[~m0] += preds[mname][~m0].astype(np.float64) * w_n0[mi][None, None, None, :]
        if np.any(m0):
            out[m0] += preds[mname][m0].astype(np.float64) * w_00[mi][None, None, None, :]

    if np.any(m0):
        idx0 = np.flatnonzero(m0)
        p00 = model_obj["spec00"].predict(bundle, idx0)
        out[m0] += p00.astype(np.float64) * w_00[-1][None, None, None, :]

    if np.any(~m0):
        an_res = model_obj["analog"].predict_residual(bundle)
        out[~m0] += an_res[~m0].astype(np.float64) * model_obj["analog_alpha"][None, None, None, :]

    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return out.astype(np.float32)
