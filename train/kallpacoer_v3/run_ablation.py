"""
Phase 1 Scientific Ablation & Multi-Family 3-Fold Chronological Benchmark for KallpaCOER v3.

Ultra-lean RAM (< 1.5 GB RSS) + Resumable Disk Cache (`train/kallpacoer_v3/cache/`):
- Only ONE fold bundle is ever in memory at a time!
- Every completed run saves its OOF predictions + metrics immediately to disk and resumes cleanly.

Evaluates strictly leak-free on 3 expanding chronological folds:
  - may_late  (May 16-30, 2024)
  - jun_01_15 (Jun 01-15, 2024 = R2 corte_alternativo, EXTREME DRY WEEK twin of July test!)
  - jun_16_30 (Jun 16-30, 2024 = R2 junio / official starter split)

Directly compares against KallpaCOER R2 + RH/UV (0.47061 on jun_01_15, 0.48224 on jun_16_30).
"""

from __future__ import annotations

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.kallpacoer_v3.models import PerHourPhysicsRidge, Specialist00ZRidge
from train.kallpacoer_v3.optim_tools import evaluate_official, optimize_simplex_weights
from train.kallpacoer_v3.trainer import CHRONO_FOLDS, TrainConfig, prepare_fold_bundles, train_neural_fold

CACHE_DIR = ROOT / "train" / "kallpacoer_v3" / "cache" / "phase1"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_cached(
    key: str,
    cfg: TrainConfig,
    fd: dict,
    dev: torch.device,
) -> tuple[np.ndarray, dict]:
    npz_p = CACHE_DIR / f"{key}.npz"
    meta_p = CACHE_DIR / f"{key}.json"
    if npz_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        pred = np.load(npz_p)["pred"]
        return pred, meta

    res = train_neural_fold(cfg, fd["tr_bundle"], fd["Y_tr"], fd["t_tr"], fd["norm"], fd["va_bundle"], fd["Y_va"], device=dev)
    meta = {
        "final": res["final_metrics"],
        "best_3h": res["best_metrics"]["skill_3h"],
        "best_ep": res["best_epoch"],
        "sec": res["elapsed_s"],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_p, pred=res["final_pred"])
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return res["final_pred"], meta


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase1] Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}) | RSS={rss_mb():.0f} MB", flush=True)

    tr = np.load(ROOT / "data" / "train.npz")
    static = dict(np.load(ROOT / "data" / "static.npz"))
    X, Y, times = tr["X"], tr["Y"], tr["times"].astype(str)

    # --- 1. Controlled Ablations on jun_01_15 & jun_16_30 (ONE fold in RAM at a time!) ---
    print("\n=== 1. CONTROLLED ABLATIONS (AndesUNetFiLMv3, 45 epochs, FINAL EMA unbiased!) ===", flush=True)
    abl_bidir_cfgs = [
        ("A1_bidir_base", TrainConfig(arch="unet_film", width=64, epochs=45, lr=1.5e-3, weight_decay=1.5e-2, mode="bidir")),
        ("A3_bidir_recency60", TrainConfig(arch="unet_film", width=64, epochs=45, lr=1.5e-3, weight_decay=1.5e-2, recency_halflife_days=60.0, mode="bidir")),
        ("A4_bidir_grad002", TrainConfig(arch="unet_film", width=64, epochs=45, lr=1.5e-3, weight_decay=1.5e-2, grad_weight=0.02, mode="bidir")),
        ("A5_bidir_h3boost15", TrainConfig(arch="unet_film", width=64, epochs=45, lr=1.5e-3, weight_decay=1.5e-2, hour3_boost=1.5, mode="bidir")),
    ]
    abl_detail: dict[str, dict] = {k: {} for k, _ in abl_bidir_cfgs}
    abl_detail["A2_causal_base"] = {}

    for fname, start, stop in (("jun_01_15", "2024060100", "2024061600"), ("jun_16_30", "2024061600", "2024070100")):
        fd = prepare_fold_bundles(X, Y, times, static, start, stop, mode="bidir")
        print(f"  [bidir {fname}] coarse={fd['tr_bundle']['coarse'].shape[1]} fine={fd['tr_bundle']['fine'].shape[1]} | RSS={rss_mb():.0f} MB", flush=True)
        for label, cfg in abl_bidir_cfgs:
            _, meta = run_cached(f"abl_{label}_{fname}", cfg, fd, dev)
            abl_detail[label][fname] = meta
            print(
                f"    {label:20s} {fname:10s} | FINAL={meta['final']['skill_3h']:.5f} (BEST={meta['best_3h']:.5f}@{meta['best_ep']}) "
                f"| rmse={meta['final']['rmse_3h']} | 00Z={meta['final']['rmse_00z']} | {meta['sec']:.1f}s | RSS={rss_mb():.0f}MB",
                flush=True,
            )
        del fd
        gc.collect()

    # Causal comparison (one fold at a time!)
    cfg_c = TrainConfig(arch="unet_film", width=64, epochs=45, lr=1.5e-3, weight_decay=1.5e-2, mode="causal")
    for fname, start, stop in (("jun_01_15", "2024060100", "2024061600"), ("jun_16_30", "2024061600", "2024070100")):
        fd = prepare_fold_bundles(X, Y, times, static, start, stop, mode="causal")
        _, meta = run_cached(f"abl_A2_causal_base_{fname}", cfg_c, fd, dev)
        abl_detail["A2_causal_base"][fname] = meta
        print(
            f"    {'A2_causal_base':20s} {fname:10s} | FINAL={meta['final']['skill_3h']:.5f} (BEST={meta['best_3h']:.5f}@{meta['best_ep']}) "
            f"| rmse={meta['final']['rmse_3h']} | 00Z={meta['final']['rmse_00z']} | {meta['sec']:.1f}s",
            flush=True,
        )
        del fd
        gc.collect()

    abl_summary = {}
    print("\n  --- ABLATION SUMMARY (2-Fold June Mean FINAL EMA) ---", flush=True)
    for label, d in abl_detail.items():
        m_fin = float(np.mean([d["jun_01_15"]["final"]["skill_3h"], d["jun_16_30"]["final"]["skill_3h"]]))
        m_best = float(np.mean([d["jun_01_15"]["best_3h"], d["jun_16_30"]["best_3h"]]))
        abl_summary[label] = {"mean_fin": m_fin, "mean_best": m_best, "jun_01_15": d["jun_01_15"], "jun_16_30": d["jun_16_30"]}
        print(
            f"  {label:20s} | mean_FINAL={m_fin:.5f} (jun01={d['jun_01_15']['final']['skill_3h']:.5f}, jun16={d['jun_16_30']['final']['skill_3h']:.5f}) | mean_BEST={m_best:.5f}",
            flush=True,
        )

    best_mode = "bidir" if abl_summary["A1_bidir_base"]["mean_fin"] >= abl_summary["A2_causal_base"]["mean_fin"] else "causal"
    base_s = abl_summary["A1_bidir_base"]["mean_fin"]
    use_recency = 60.0 if abl_summary["A3_bidir_recency60"]["mean_fin"] > base_s + 0.0005 else 0.0
    use_grad = 0.02 if abl_summary["A4_bidir_grad002"]["mean_fin"] > base_s + 0.0005 else 0.0
    use_h3 = 1.5 if abl_summary["A5_bidir_h3boost15"]["mean_fin"] > base_s + 0.0005 else 1.0
    print(f"\n>>> Winning recipe: mode={best_mode}, recency={use_recency}, grad_weight={use_grad}, hour3_boost={use_h3}", flush=True)

    # --- 2. All 5 Diverse Families Across ALL 3 Chronological Folds (ONE fold in RAM at a time!) ---
    print(f"\n=== 2. ALL 5 DIVERSE FAMILIES ACROSS ALL 3 CHRONOLOGICAL FOLDS ({best_mode}) ===", flush=True)
    families = [
        ("unet_film", TrainConfig(arch="unet_film", width=64, epochs=50, lr=1.5e-3, weight_decay=1.5e-2, drop_path=0.08, recency_halflife_days=use_recency, grad_weight=use_grad, hour3_boost=use_h3, seed=42, mode=best_mode)),
        ("convnext_unet", TrainConfig(arch="convnext_unet", width=64, epochs=50, lr=1.5e-3, weight_decay=2.0e-2, drop_path=0.10, recency_halflife_days=use_recency, grad_weight=use_grad, hour3_boost=use_h3, seed=101, mode=best_mode)),
        ("fno_hybrid", TrainConfig(arch="fno_hybrid", width=64, depth=5, epochs=50, lr=1.5e-3, weight_decay=1.5e-2, drop_path=0.08, recency_halflife_days=use_recency, grad_weight=use_grad, hour3_boost=use_h3, seed=202, mode=best_mode)),
        ("cross_attn_unet", TrainConfig(arch="cross_attn_unet", width=64, epochs=50, lr=1.2e-3, weight_decay=1.5e-2, drop_path=0.08, recency_halflife_days=use_recency, grad_weight=use_grad, hour3_boost=use_h3, seed=303, mode=best_mode)),
    ]

    oof_preds: dict[str, dict[str, np.ndarray]] = {fname: {} for fname, _, _ in CHRONO_FOLDS}
    spec00_oof: dict[str, np.ndarray] = {}
    val_targets: dict[str, np.ndarray] = {}
    val_hours: dict[str, np.ndarray] = {}
    family_scores: dict[str, dict[str, dict]] = {name: {} for name, _ in families}
    family_scores["physics_ridge"] = {}
    family_scores["spec00_ridge"] = {}

    for fname, start, stop in CHRONO_FOLDS:
        print(f"\n--- Fold {fname} ({start}..{stop}) | RSS={rss_mb():.0f} MB ---", flush=True)
        fd = prepare_fold_bundles(X, Y, times, static, start, stop, mode=best_mode)
        tr_b, va_b = fd["tr_bundle"], fd["va_bundle"]
        Y_tr, t_tr, Y_va = fd["Y_tr"], fd["t_tr"], fd["Y_va"]
        val_targets[fname] = Y_va
        val_hours[fname] = va_b["hours"]

        # Non-neural PerHourPhysicsRidge
        r_npz = CACHE_DIR / f"fam_physics_ridge_{best_mode}_{fname}.npz"
        if r_npz.exists():
            p_r = np.load(r_npz)["pred"]
        else:
            r_model = PerHourPhysicsRidge(alpha=45.0, halflife_days=45.0).fit(tr_b, Y_tr, t_tr, np.arange(len(Y_tr)))
            p_r = r_model.predict(va_b, np.arange(len(Y_va)))
            np.savez_compressed(r_npz, pred=p_r)
        oof_preds[fname]["physics_ridge"] = p_r
        m_r = evaluate_official(p_r, Y_va, va_b["hours"])
        family_scores["physics_ridge"][fname] = m_r
        print(f"  {'physics_ridge':16s} | 3h={m_r['skill_3h']:.5f} | rmse={m_r['rmse_3h']}", flush=True)

        # 00 UTC Specialist Ridge
        s0_npz = CACHE_DIR / f"fam_spec00_ridge_{best_mode}_{fname}.npz"
        va_00 = np.flatnonzero(va_b["hours"] == 0)
        if s0_npz.exists():
            p_00 = np.load(s0_npz)["pred"]
        else:
            s0 = Specialist00ZRidge(alpha=30.0).fit(tr_b, Y_tr, np.arange(len(Y_tr)))
            p_00 = s0.predict(va_b, va_00)
            np.savez_compressed(s0_npz, pred=p_00)
        spec00_oof[fname] = p_00
        m_00 = evaluate_official(p_00, Y_va[va_00], va_b["hours"][va_00])
        family_scores["spec00_ridge"][fname] = m_00
        print(f"  {'spec00_ridge':16s} | 00Z={m_00['skill_00z']:.5f} | rmse00={m_00['rmse_00z']}", flush=True)

        # 4 Neural Families
        for fam_name, cfg in families:
            pred_f, meta = run_cached(f"fam_{fam_name}_{best_mode}_{fname}", cfg, fd, dev)
            oof_preds[fname][fam_name] = pred_f
            m_f = meta["final"]
            family_scores[fam_name][fname] = {**m_f, "best_3h": meta["best_3h"], "best_ep": meta["best_ep"], "sec": meta["sec"]}
            print(
                f"  {fam_name:16s} | 3h={m_f['skill_3h']:.5f} (best={meta['best_3h']:.5f}@{meta['best_ep']}) "
                f"| rmse={m_f['rmse_3h']} | 00Z={m_f['rmse_00z']} | {meta['sec']:.1f}s",
                flush=True,
            )

        del fd, tr_b, va_b
        gc.collect()

    # --- 3. Multi-Family Summary & Strictly Out-of-Fold Ensemble ---
    print("\n=== 3. SUMMARY & STRICT LEAVE-ONE-FOLD-OUT ENSEMBLE ===", flush=True)
    model_names = ["unet_film", "convnext_unet", "fno_hybrid", "cross_attn_unet", "physics_ridge"]
    for mname in model_names:
        s_all = [family_scores[mname][f]["skill_3h"] for f, _, _ in CHRONO_FOLDS]
        print(
            f"  SINGLE {mname:16s} | 3fold_mean={np.mean(s_all):.5f} | may={s_all[0]:.5f} "
            f"| jun01={s_all[1]:.5f} | jun16={s_all[2]:.5f}",
            flush=True,
        )

    ens_report = {}
    for fname, _, _ in CHRONO_FOLDS:
        Y_va = val_targets[fname]
        hrs_va = val_hours[fname]
        m0 = hrs_va == 0

        p_ens4 = np.mean([oof_preds[fname][m] for m in model_names[:4]], axis=0).astype(np.float32)
        m_ens4 = evaluate_official(p_ens4, Y_va, hrs_va)

        p_ens4_s0 = p_ens4.copy()
        p_ens4_s0[m0] = 0.5 * p_ens4[m0] + 0.5 * spec00_oof[fname]
        m_ens4_s0 = evaluate_official(p_ens4_s0, Y_va, hrs_va)

        other_folds = [f for f, _, _ in CHRONO_FOLDS if f != fname]
        Y_o = np.concatenate([val_targets[f][(val_hours[f] % 3) == 0] for f in other_folds], axis=0)
        H_o = np.concatenate([val_hours[f][(val_hours[f] % 3) == 0] for f in other_folds], axis=0)
        P_o = [
            np.concatenate([oof_preds[f][m][(val_hours[f] % 3) == 0] for f in other_folds], axis=0)
            for m in model_names
        ]
        mn0_o = H_o != 0
        m0_o = H_o == 0
        w_n0, _ = optimize_simplex_weights([p[mn0_o] for p in P_o], Y_o[mn0_o], l2_reg=1e-3)
        P_o0 = [p[m0_o] for p in P_o] + [np.concatenate([spec00_oof[f] for f in other_folds], axis=0)]
        w_00, _ = optimize_simplex_weights(P_o0, Y_o[m0_o], l2_reg=1e-3)

        p_lofo = np.zeros_like(Y_va, dtype=np.float64)
        for mi, mname in enumerate(model_names):
            p_lofo[~m0] += oof_preds[fname][mname][~m0].astype(np.float64) * w_n0[mi][None, None, None, :]
            p_lofo[m0] += oof_preds[fname][mname][m0].astype(np.float64) * w_00[mi][None, None, None, :]
        p_lofo[m0] += spec00_oof[fname].astype(np.float64) * w_00[-1][None, None, None, :]
        p_lofo[..., 0] = np.clip(p_lofo[..., 0], 0.0, 100.0)
        m_lofo = evaluate_official(p_lofo.astype(np.float32), Y_va, hrs_va)

        ens_report[fname] = {
            "ens4_equal": m_ens4,
            "ens4_plus_spec00": m_ens4_s0,
            "lofo_slsqp": m_lofo,
            "w_n0": np.round(w_n0, 3).tolist(),
            "w_00": np.round(w_00, 3).tolist(),
        }
        print(
            f"  ENSEMBLE {fname:10s} | Ens4={m_ens4['skill_3h']:.5f} | Ens4+00Z={m_ens4_s0['skill_3h']:.5f} "
            f"| LOFO-SLSQP={m_lofo['skill_3h']:.5f} | RMSE={m_lofo['rmse_3h']} | 00Z={m_lofo['rmse_00z']}",
            flush=True,
        )

    m_lofo_3 = float(np.mean([ens_report[f]["lofo_slsqp"]["skill_3h"] for f, _, _ in CHRONO_FOLDS]))
    m_ens4_3 = float(np.mean([ens_report[f]["ens4_plus_spec00"]["skill_3h"] for f, _, _ in CHRONO_FOLDS]))
    print(f"\n>>> 3-FOLD MEAN: Ens4+00Z={m_ens4_3:.5f} | LOFO-SLSQP={m_lofo_3:.5f}", flush=True)
    print(
        f">>> VS R2+RH/UV BENCHMARK: jun01={ens_report['jun_01_15']['lofo_slsqp']['skill_3h']:.5f} (R2: 0.47061) "
        f"| jun16={ens_report['jun_16_30']['lofo_slsqp']['skill_3h']:.5f} (R2: 0.48224)",
        flush=True,
    )

    out_path = ROOT / "train" / "kallpacoer_v3" / "phase1_ablation_report.json"
    out_path.write_text(
        json.dumps(
            {
                "best_mode": best_mode,
                "recipe": {"recency": use_recency, "grad_weight": use_grad, "hour3_boost": use_h3},
                "ablations": abl_summary,
                "families": family_scores,
                "ensembles": ens_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Phase1] Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
