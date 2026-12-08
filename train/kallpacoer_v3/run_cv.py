"""
Stage B: Full 8-Model Multi-Family 3-Fold Strict Chronological Cross-Validation for KallpaCOER v3.

Supports `--fold may_late|jun_01_15|jun_16_30|aggregate|all` so each fold can run in its
own fresh OS process (guaranteeing < 2.2 GB peak RAM with zero glibc arena creep!).
"""

from __future__ import annotations

import argparse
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

CACHE_DIR = ROOT / "train" / "kallpacoer_v3" / "cache" / "stage_b"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def get_model_specs() -> list[tuple[str, TrainConfig]]:
    """6 diverse neural specs across 5 distinct architecture families + 2 temporal views."""
    common = dict(
        epochs=18,
        batch_size=64,
        weight_decay=3.0e-2,
        ema_decay=0.985,
        noise_std=0.05,
        mixup_prob=0.65,
        mixup_alpha=0.40,
        recency_halflife_days=45.0,
    )
    return [
        ("unet_film_bidir5", TrainConfig(arch="unet_film", width=48, lr=2.0e-3, drop_path=0.10, spatial_drop=0.08, seed=42, window_mode="bidir5", **common)),
        ("convnext_bidir5", TrainConfig(arch="convnext_unet", width=48, lr=2.0e-3, drop_path=0.12, spatial_drop=0.08, seed=101, window_mode="bidir5", **common)),
        ("tfno_bidir5", TrainConfig(arch="tfno_hybrid", width=56, depth=4, lr=1.8e-3, drop_path=0.10, spatial_drop=0.08, seed=202, window_mode="bidir5", **common)),
        ("cross_attn_bidir5", TrainConfig(arch="cross_attn_unet", width=48, lr=1.5e-3, drop_path=0.10, spatial_drop=0.08, seed=303, window_mode="bidir5", **common)),
        ("dilated_bidir5", TrainConfig(arch="dilated_context", width=56, lr=2.0e-3, drop_path=0.10, spatial_drop=0.08, seed=404, window_mode="bidir5", **common)),
        (
            "unet_causal3_wind",
            TrainConfig(
                arch="unet_film",
                width=48,
                lr=2.0e-3,
                drop_path=0.10,
                spatial_drop=0.08,
                var_boost=(1.0, 1.0, 1.15, 1.20),
                seed=505,
                window_mode="causal3",
                **common,
            ),
        ),
    ]


def run_cached_neural(key: str, cfg: TrainConfig, fd: dict, dev: torch.device) -> tuple[np.ndarray, dict]:
    npz_p = CACHE_DIR / f"{key}.npz"
    meta_p = CACHE_DIR / f"{key}.json"
    if npz_p.exists() and meta_p.exists():
        return np.load(npz_p)["pred"], json.loads(meta_p.read_text(encoding="utf-8"))

    res = train_neural_fold(cfg, fd["tr_bundle"], fd["Y_tr"], fd["t_tr"], fd["norm"], fd["va_bundle"], fd["Y_va"], device=dev)
    meta = {
        "final": res["final_metrics"],
        "best_3h": res["best_metrics"]["skill_3h"],
        "best_ep": res["best_epoch"],
        "sec": res["elapsed_s"],
    }
    np.savez_compressed(npz_p, pred=res["final_pred"])
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return res["final_pred"], meta


def run_one_fold(fname: str, start: str, stop: str, X: np.ndarray, Y: np.ndarray, times: np.ndarray, static: dict, dev: torch.device) -> None:
    specs = get_model_specs()
    bidir_specs = [(n, c) for n, c in specs if c.window_mode == "bidir5"]
    causal_specs = [(n, c) for n, c in specs if c.window_mode == "causal3"]

    print(f"\n================ FOLD {fname} ({start}..{stop}) | RSS={rss_mb():.0f} MB ================", flush=True)
    # Only build bidir5 bundle if at least one bidir5 artifact isn't cached yet
    need_bidir = any(
        not (CACHE_DIR / f"{n}_{fname}.npz").exists()
        for n in ["physics_ridge", "spec00_ridge"] + [m for m, _ in bidir_specs]
    )
    if need_bidir:
        fd_b = prepare_fold_bundles(X, Y, times, static, start, stop, window_mode="bidir5", anchor_halflife_days=60.0)
        Y_va = fd_b["Y_va"]
        hrs_va = fd_b["va_bundle"]["hours"]

        r_npz = CACHE_DIR / f"physics_ridge_{fname}.npz"
        if not r_npz.exists():
            rm = PerHourPhysicsRidge(alpha=45.0, halflife_days=45.0).fit(
                fd_b["tr_bundle"], fd_b["Y_tr"], fd_b["t_tr"], np.arange(len(fd_b["Y_tr"]))
            )
            p_r = rm.predict(fd_b["va_bundle"], np.arange(len(Y_va)))
            np.savez_compressed(r_npz, pred=p_r)
        else:
            p_r = np.load(r_npz)["pred"]
        m_r = evaluate_official(p_r, Y_va, hrs_va)
        print(f"  {'physics_ridge':20s} | 3h={m_r['skill_3h']:.5f} | rmse={m_r['rmse_3h']} | RSS={rss_mb():.0f}MB", flush=True)

        s0_npz = CACHE_DIR / f"spec00_ridge_{fname}.npz"
        va_00 = np.flatnonzero(hrs_va == 0)
        if not s0_npz.exists():
            s0 = Specialist00ZRidge(alpha=30.0).fit(fd_b["tr_bundle"], fd_b["Y_tr"], np.arange(len(fd_b["Y_tr"])))
            p_00 = s0.predict(fd_b["va_bundle"], va_00)
            np.savez_compressed(s0_npz, pred=p_00)
        else:
            p_00 = np.load(s0_npz)["pred"]
        m_00 = evaluate_official(p_00, Y_va[va_00], hrs_va[va_00])
        print(f"  {'spec00_ridge':20s} | 00Z={m_00['skill_00z']:.5f} | rmse00={m_00['rmse_00z']}", flush=True)

        for mname, cfg in bidir_specs:
            _, meta = run_cached_neural(f"{mname}_{fname}", cfg, fd_b, dev)
            fm = meta["final"]
            print(
                f"  {mname:20s} | FINAL={fm['skill_3h']:.5f} (BEST={meta['best_3h']:.5f}@{meta['best_ep']}) "
                f"| rmse={fm['rmse_3h']} | 00Z={fm['rmse_00z']} | {meta['sec']:.1f}s | RSS={rss_mb():.0f}MB",
                flush=True,
            )
        del fd_b
        gc.collect()
    else:
        print(f"  [cached] All bidir5 models for {fname} already present.", flush=True)

    need_causal = any(not (CACHE_DIR / f"{m}_{fname}.npz").exists() for m, _ in causal_specs)
    if need_causal:
        fd_c = prepare_fold_bundles(X, Y, times, static, start, stop, window_mode="causal3", anchor_halflife_days=60.0)
        for mname, cfg in causal_specs:
            _, meta = run_cached_neural(f"{mname}_{fname}", cfg, fd_c, dev)
            fm = meta["final"]
            print(
                f"  {mname:20s} | FINAL={fm['skill_3h']:.5f} (BEST={meta['best_3h']:.5f}@{meta['best_ep']}) "
                f"| rmse={fm['rmse_3h']} | 00Z={fm['rmse_00z']} | {meta['sec']:.1f}s | RSS={rss_mb():.0f}MB",
                flush=True,
            )
        del fd_c
        gc.collect()
    else:
        print(f"  [cached] All causal3 models for {fname} already present.", flush=True)


def aggregate_cv(Y: np.ndarray, times: np.ndarray) -> None:
    specs = get_model_specs()
    neural_names = [n for n, _ in specs]
    all_model_names = neural_names + ["physics_ridge"]

    oof_preds: dict[str, dict[str, np.ndarray]] = {f: {} for f, _, _ in CHRONO_FOLDS}
    spec00_oof: dict[str, np.ndarray] = {}
    val_targets: dict[str, np.ndarray] = {}
    val_hours: dict[str, np.ndarray] = {}
    metrics_by_model: dict[str, dict[str, dict]] = {n: {} for n in all_model_names + ["spec00_ridge"]}

    for fname, start, stop in CHRONO_FOLDS:
        va_idx = np.flatnonzero((times >= start) & (times < stop))
        Y_va = Y[va_idx]
        hrs_va = np.array([int(s[-2:]) for s in times[va_idx]], dtype=np.int64)
        val_targets[fname] = Y_va
        val_hours[fname] = hrs_va

        for mname in all_model_names:
            p = np.load(CACHE_DIR / f"{mname}_{fname}.npz")["pred"]
            oof_preds[fname][mname] = p
            metrics_by_model[mname][fname] = evaluate_official(p, Y_va, hrs_va)

        p00 = np.load(CACHE_DIR / f"spec00_ridge_{fname}.npz")["pred"]
        spec00_oof[fname] = p00
        m0 = hrs_va == 0
        metrics_by_model["spec00_ridge"][fname] = evaluate_official(p00, Y_va[m0], hrs_va[m0])

    print("\n================ 3-FOLD INDIVIDUAL MODEL SUMMARY ================", flush=True)
    for mname in all_model_names:
        sc = [metrics_by_model[mname][f]["skill_3h"] for f, _, _ in CHRONO_FOLDS]
        print(
            f"  {mname:20s} | 3fold={np.mean(sc):.5f} | may={sc[0]:.5f} | jun01={sc[1]:.5f} | jun16={sc[2]:.5f}",
            flush=True,
        )

    print("\n================ STRICT LEAVE-ONE-FOLD-OUT ENSEMBLE RESULTS ================", flush=True)
    ens_report = {}
    lofo_preds_all, lofo_true_all, lofo_hrs_all = [], [], []

    for fname, _, _ in CHRONO_FOLDS:
        Y_va = val_targets[fname]
        hrs_va = val_hours[fname]
        m0 = hrs_va == 0

        p_eq = np.mean([oof_preds[fname][n] for n in neural_names], axis=0).astype(np.float32)
        m_eq = evaluate_official(p_eq, Y_va, hrs_va)

        p_eq0 = p_eq.copy()
        p_eq0[m0] = 0.5 * p_eq[m0] + 0.5 * spec00_oof[fname]
        m_eq0 = evaluate_official(p_eq0, Y_va, hrs_va)

        others = [f for f, _, _ in CHRONO_FOLDS if f != fname]
        Y_o = np.concatenate([val_targets[f][(val_hours[f] % 3) == 0] for f in others], axis=0)
        H_o = np.concatenate([val_hours[f][(val_hours[f] % 3) == 0] for f in others], axis=0)
        P_o = [np.concatenate([oof_preds[f][m][(val_hours[f] % 3) == 0] for f in others], axis=0) for m in all_model_names]
        mn0_o = H_o != 0
        m0_o = H_o == 0

        w_n0, _ = optimize_simplex_weights([p[mn0_o] for p in P_o], Y_o[mn0_o], l2_reg=2e-3)
        P_o0 = [p[m0_o] for p in P_o] + [np.concatenate([spec00_oof[f] for f in others], axis=0)]
        w_00, _ = optimize_simplex_weights(P_o0, Y_o[m0_o], l2_reg=2e-3)

        p_lofo = np.zeros_like(Y_va, dtype=np.float64)
        for mi, mname in enumerate(all_model_names):
            p_lofo[~m0] += oof_preds[fname][mname][~m0].astype(np.float64) * w_n0[mi][None, None, None, :]
            p_lofo[m0] += oof_preds[fname][mname][m0].astype(np.float64) * w_00[mi][None, None, None, :]
        p_lofo[m0] += spec00_oof[fname].astype(np.float64) * w_00[-1][None, None, None, :]
        p_lofo[..., 0] = np.clip(p_lofo[..., 0], 0.0, 100.0)
        p_lofo_f = p_lofo.astype(np.float32)
        m_lofo = evaluate_official(p_lofo_f, Y_va, hrs_va)

        lofo_preds_all.append(p_lofo_f)
        lofo_true_all.append(Y_va)
        lofo_hrs_all.append(hrs_va)

        ens_report[fname] = {
            "equal_neural": m_eq,
            "equal_neural_plus_00z": m_eq0,
            "lofo_slsqp": m_lofo,
            "w_n0": np.round(w_n0, 4).tolist(),
            "w_00": np.round(w_00, 4).tolist(),
        }
        print(
            f"  {fname:10s} | EqNeural={m_eq['skill_3h']:.5f} | Eq+00Z={m_eq0['skill_3h']:.5f} "
            f"| LOFO-SLSQP={m_lofo['skill_3h']:.5f} | RMSE={m_lofo['rmse_3h']} | 00Z={m_lofo['rmse_00z']}",
            flush=True,
        )

    Y_all = np.concatenate([val_targets[f][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0)
    H_all = np.concatenate([val_hours[f][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0)
    P_all = [np.concatenate([oof_preds[f][m][(val_hours[f] % 3) == 0] for f, _, _ in CHRONO_FOLDS], axis=0) for m in all_model_names]
    w_prod_n0, _ = optimize_simplex_weights([p[H_all != 0] for p in P_all], Y_all[H_all != 0], l2_reg=2e-3)
    P_all0 = [p[H_all == 0] for p in P_all] + [np.concatenate([spec00_oof[f] for f, _, _ in CHRONO_FOLDS], axis=0)]
    w_prod_00, _ = optimize_simplex_weights(P_all0, Y_all[H_all == 0], l2_reg=2e-3)

    pooled_lofo = evaluate_official(
        np.concatenate(lofo_preds_all, axis=0),
        np.concatenate(lofo_true_all, axis=0),
        np.concatenate(lofo_hrs_all, axis=0),
    )

    print("\n================ FINAL 3-FOLD POOLED LOFO SCORE ================", flush=True)
    print(f"  POOLED 45-DAY LOFO SKILL: {pooled_lofo['skill_3h']:.5f} | RMSE={pooled_lofo['rmse_3h']} | 00Z={pooled_lofo['rmse_00z']}", flush=True)
    print(
        f"  VS R2+RH/UV BENCHMARK: jun_01_15 = {ens_report['jun_01_15']['lofo_slsqp']['skill_3h']:.5f} (R2: 0.47061, delta={ens_report['jun_01_15']['lofo_slsqp']['skill_3h']-0.47061:+.5f}) "
        f"| jun_16_30 = {ens_report['jun_16_30']['lofo_slsqp']['skill_3h']:.5f} (R2: 0.48224, delta={ens_report['jun_16_30']['lofo_slsqp']['skill_3h']-0.48224:+.5f})",
        flush=True,
    )
    print("\n  Production weights (03-21Z) per [RH, T, U, V]:", flush=True)
    for mname, row in zip(all_model_names, w_prod_n0):
        print(f"    {mname:20s}: {np.round(row, 4).tolist()}", flush=True)
    print("  Production weights (00Z) per [RH, T, U, V]:", flush=True)
    for mname, row in zip(all_model_names + ["spec00_ridge"], w_prod_00):
        print(f"    {mname:20s}: {np.round(row, 4).tolist()}", flush=True)

    out_path = ROOT / "train" / "kallpacoer_v3" / "stage_b_cv_report.json"
    out_path.write_text(
        json.dumps(
            {
                "model_names_n0": all_model_names,
                "model_names_00": all_model_names + ["spec00_ridge"],
                "metrics_by_model": metrics_by_model,
                "ensembles": ens_report,
                "pooled_45d_lofo": pooled_lofo,
                "production_weights": {
                    "non_00z": np.round(w_prod_n0, 6).tolist(),
                    "utc_00z": np.round(w_prod_00, 6).tolist(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[StageB CV] Saved final report -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold", choices=["may_late", "jun_01_15", "jun_16_30", "aggregate", "all"], default="all")
    args = p.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = np.load(ROOT / "data" / "train.npz")
    static = dict(np.load(ROOT / "data" / "static.npz"))
    X, Y, times = tr["X"], tr["Y"], tr["times"].astype(str)

    fold_map = {f: (s, e) for f, s, e in CHRONO_FOLDS}
    if args.fold in fold_map:
        s, e = fold_map[args.fold]
        run_one_fold(args.fold, s, e, X, Y, times, static, dev)
    elif args.fold == "aggregate":
        aggregate_cv(Y, times)
    else:
        for fname, s, e in CHRONO_FOLDS:
            run_one_fold(fname, s, e, X, Y, times, static, dev)
        aggregate_cv(Y, times)


if __name__ == "__main__":
    main()
