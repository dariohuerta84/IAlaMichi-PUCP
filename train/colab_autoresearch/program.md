# KallpaCOER AutoResearch Charter (`karpathy/autoresearch` Pattern)

Adapted from [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (MIT) for **Hackathon IA PUCP 2026** (GFS ~27 km `17×13×4` → WRF 3 km `70×35×4` over Cordillera Blanca, Peru).

## Hard Compliance Rules (Non-Negotiable)
1. **Official Data Only:** Exclusively `data/train.npz`, `data/test.npz`, `data/static.npz`. Zero external datasets, zero Open-Meteo fetching for training/submission.
2. **OSI-Approved Open Source Only:** PyTorch, NumPy, SciPy, Pandas, XGBoost (Apache-2.0), LightGBM (MIT), Optuna (MIT), `timm`-style EMA/DropPath (Apache-2.0), `neuraloperator`-style TFNO (MIT).
3. **Zero Leakage:** All scalers, hourly climatologies, GFS bias maps, Ridge matrices, analogues, and ensemble weights are fit **strictly inside each fold's training split** (`times < fold_start`).
4. **Official Metric:**
   $$\text{Skill} = 1 - \frac{1}{4}\left(\frac{\text{RMSE}_{RH}}{25.360} + \frac{\text{RMSE}_{T}}{2.0652} + \frac{\text{RMSE}_{U}}{2.6776} + \frac{\text{RMSE}_{V}}{2.0876}\right)$$
   Evaluated strictly on 3-hourly UTC timestamps (`00, 03, 06, 09, 12, 15, 18, 21 UTC`).
5. **Chronological Expanding 3-Fold Validation:**
   - `may_late`: `2024051600 .. 2024053100`
   - `jun_01_15`: `2024060100 .. 2024061600` (R2+RH/UV benchmark = `0.470613`)
   - `jun_16_30`: `2024061600 .. 2024070100` (R2+RH/UV benchmark = `0.482236`)
6. **Product Parity:** Final exported bundle `modelo_colab_pro.pt` (`< 100 MB`, FP16 state_dicts + inference stats) runs identically for Kaggle `submission_colab_pro.csv` and `KallpaCOER 3D` (`app/model_adapter.py`).

## Fixed-Budget AutoResearch Loop Protocol
1. Every hypothesis modifies one controlled axis at a time on the same 2 dry-season June folds (`jun_01_15` and `jun_16_30`).
2. Decision metric: **unbiased final-EMA 2-fold June mean Skill Score** (no early-stopping peeking).
3. **KEEP** if `mean_jun_skill > best_skill + 0.0003`; otherwise **DISCARD**.
4. Log every trial to `outputs/results.tsv`.
5. Promote the winning recipe into the **7-Family Multi-Paradigm 3-Fold Ensemble** (`unet_split`, `convnextv2_unet`, `tfno_hybrid`, `cross_attn_unet`, `dilated_context`, `bigru_st_unet`, `xgb_gpu`, `physics_ridge`, `spec00_ridge`, `subgrid_analogs`), fit strictly out-of-fold **LOFO-SLSQP** regime weights (`00 UTC` vs `03–21 UTC`), then refit on 100% of `train.npz` (Feb 18 – Jun 30) to generate `submission_colab_pro.csv` and `modelo_colab_pro.pt`.
