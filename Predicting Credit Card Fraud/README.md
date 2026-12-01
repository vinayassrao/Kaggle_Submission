# Predicting Credit Card Fraud

Competition: https://www.kaggle.com/competitions/playground-series-s6e11 (Kaggle Playground Series S6E11)

Predict the probability that a card transaction is fraud (`is_fraud`). Only 1.67% of the 699,960 training rows are fraud.
**Metric:** ROC AUC. **Submission:** `id,is_fraud` with probabilities for 299,984 test rows.

## Setup

```bash
python -m pip install pandas scikit-learn lightgbm xgboost catboost imbalanced-learn matplotlib
```

Download the competition data from https://www.kaggle.com/competitions/playground-series-s6e11/data into `data/` (`train.csv`, `test.csv`, `sample_submission.csv`).
External original dataset (CC0-1.0, 20k rows): https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026 → `orig_20k/credit_card_fraud_2026.csv` (explicitly allowed under Rules Section 2.6a/b). Run scripts from this folder.

## Final Result

- **Private leaderboard: #161 of 3,768 teams (top 4.3%), private AUC `0.94948`** with `v55_wide_fp_stack`, up 215 places from the public leaderboard. The public top collapsed (public #1 at 0.97051 finished #1907); honest, CV-backed stacks held their order.
- **Selected `2/2`:** `v55_wide_fp_stack` (public `0.95291`, private **`0.94948`**, counted) and `submission_b504_wide05.csv` (public `0.95681`, private `0.94674`: a public-LB-fitted file that lost its whole lead).
- Best private file during the competition: `blend_z14_60_v52_40.csv` (`0.94956`, not selected); `submission_best_z14.csv` scored `0.94953`.
- **After the close (late submission, unranked): `e2_clean_cbag` scored private `0.94962`**, the best file of the project: the same stack rebuilt from only the 69 provenance-clean members. See the Late submissions table below.
- In-competition private table and analysis: [HANDOVER.md](HANDOVER.md) section 9. **What we could have done better, compared with the published solutions: [POSTMORTEM.md](POSTMORTEM.md).**

## Late submissions (after the close: scored, not ranked)

Each experiment tests one [POSTMORTEM](POSTMORTEM.md) lesson. It is judged first by CV with the gate in `late_gate.py`, written before any run: beat a control, better on >= 4/5 folds, paired-bootstrap 95% lower bound > 0, and the same on a second split (seed 7). Files are submitted only to record whether CV predicted private. Nothing is chosen by private score. CV = stacker OOF AUC on `StratifiedKFold(5, shuffle=True, 42)`.

| File | Experiment | CV (S42) | CV (S7) | Gate | Public | Private |
|---|---|---|---|---|---|---|
| `v55_wide_fp_stack` (reference) | 225 members, Z1-Z4 zones from the full train set (in-sample) | 0.952743 | 0.952759 | - | 0.95291 | 0.94948 |
| `e1a_v55_nozones` | E1 (a): v55 rebuilt exactly, no zones | 0.952691 | 0.952708 | baseline | 0.95287 | 0.94948 |
| `e1b_v55_mrs128` | E1 (b): only `merchant_risk_score < 12.8` | 0.952716 | 0.952732 | PASS vs (a) | 0.95290 | 0.94951 |
| (not submitted) | E1 (c): Z1-Z4 shapes re-derived inside each training fold | 0.952346 | 0.952256 | FAIL (-34.5e-5) | - | - |
| `e2_clean_cbag` | E2: provenance-clean pool (69 of 225 members), LogReg C-bag, exact solver, + mrs<12.8 | 0.952068 | 0.952121 | vs v55: FAIL (v55's CV is leaky) | 0.95222 | **0.94962** |
| `e3_laps_blend` | E3: pairwise forward selection (16 seeds) 65/35 with E2 | 0.952033 | 0.952084 | FAIL vs E2 | 0.95220 | 0.94949 |
| (not submitted) | E4: E2 + 24 group-average columns from 48 clean GBDT variants (`e4_gbdt_bank.py`, `e4_stack.py`) | 0.952090 | 0.952168 | FAIL vs E2 (+2.2e-5, 3/5 folds, CI spans 0; beats the copy control) | - | - |
| (not submitted) | E5a: E2 + replica GPT-2 trained only on the 20k original rows (60 epochs: overfit, AUC 0.690 alone) | 0.952061 | 0.952119 | FAIL vs E2 | - | - |
| (not submitted) | E5b: the same replica trained 8 epochs (AUC 0.931 alone), scored on Kaggle T4 | 0.952070 | 0.952125 | FAIL vs E2 (+0.2e-5, below the copy control +1.4e-5) | - | - |

`e2_clean_cbag` is the best private file of the whole project (+0.00014 over the counted v55; equal to the 41st-place finalist). Its CV is 65e-5 *below* v55 and its public score is lower too: v55's CV and public were both lifted by members that early-stopped on the fold they are scored on. Scripts: `e1_zones.py`, `e2_provenance.py` (member audit, `analysis/late/e2_provenance.csv`), `e2_stack.py`, `e3_laps.py`, `e4_gbdt_bank.py`, `e4_stack.py`; logs `logs_e1.log`, `logs_e2*.log`, `logs_e3.log`.

**Status (late experiments closed for now):** E1-E5 are done; E4 and E5 failed the gate and were not submitted.

> **Parked for later (we will look at it when we have time):** E6, a self-supervised transformer pretrained on train + test (masked values) and then fine-tuned (2nd place's largest single gain, +7e-5; takes days), and the E5 label-last / label-anywhere LM variants. Run them on the provenance-clean E2 pool under the same gate (`late_gate.py`).

## Iterations (shared Stratified 5-fold / 10-fold CV, seed 42)

| Version | Script | Change | CV AUC | Public LB |
|---|---|---|---|---|
| v1 | `v1_logistic_regression.py` | Logistic regression baseline | 0.94187 | - |
| v2 | `v2_lightgbm.py` | LightGBM, raw features | 0.94519 | - |
| v3 | `v3_lightgbm_features.py` | + 13 engineered features (no gain, dropped) | 0.94522 | - |
| v4 | `v4_lightgbm_tuned.py` | Regularised LightGBM (depth 4, lr 0.02, sampling) | 0.94737 | - |
| v5 | `v5_xgboost.py` | XGBoost | 0.94712 | - |
| v6 | `v6_catboost.py` | CatBoost | 0.94619 | - |
| v7 | `v7_ensemble.py` | Weighted rank blend of v4/v5/v6/v1 | **0.94744** | **0.94786** |
| v8 | `v8_imbalance.py` | Class weights / undersampling / SMOTE-NC on v4 (none helped; SMOTE 0.916) | 0.94641-0.94728 | - |
| v9 | `v9_lightgbm_woe.py` (+ `fe_v9.py`) | In-fold exact-value WoE, residual WoE, max_bin 1023 | 0.94855 | - |
| v10 | `v10_spline_logreg.py` | Spline logistic regression + WoE | 0.94721 | - |
| v11 | `v11_ebm.py` | Explainable Boosting Machine | 0.94927 | - |
| v12 / v13 / v14 | `v12_xgboost_woe.py`, `v13_catboost_woe.py`, `v14_lightgbm_extratrees.py` | Old boosters + WoE features | 0.94847 / 0.94780 / 0.94758 | - |
| v15 | `v15_stack.py` | Leak-free LogReg stack of v9-v14 | 0.94941 | **0.95010** |
| v16 | `v16_glm_boost.py` (+ `fe_keys.py`) | 73 TE keys (exact + digit + pair) → GLM → 4-leaf LightGBM, 3 seeds, full refit | 0.95121 | - |
| v17 | `v16_glm_boost.py v17_glm_lgb10 lgb 10 ...` | Same, 10-fold, 2 seeds | **0.95149** (best single) | - |
| v18 | `v16_glm_boost.py v18_glm_xgb xgb 5 ...` | GLM → depth-2 XGBoost | 0.95111 | - |
| v19 / v20 / v21 / v22 | `p2_models.py v19 / v20 / v21 / v22` | Sparse one-hot GLM / EBM + digits / sklearn MLP / raw 4-leaf LightGBM | 0.95011 / 0.94995 / 0.94259 / 0.94827 | - |
| v24 | `v24_torch_mlp.py` (run with `E:\envs\kaggle\Scripts\python.exe`) | PyTorch residual MLP on the GPU, 3 seeds, full refit (stack weight ≈ 0) | 0.94863 | - |
| v17b | `v16_glm_boost.py v17b_glm_lgb10_s100 lgb 10 2:2026:100,3:777:100 refit` | 10-fold GLM-boost LightGBM, smoothing 100 | 0.95152 | - |
| v28 | `v16_glm_boost.py v28_glm_xgb10_gpu xgbgpu 10 ...` | 10-fold GLM-boost XGBoost on GPU, 4 seeds (smoothing 20 depth-2 + smoothing 100 4-leaf lossguide) | 0.95150 | - |
| v29 | `p2_models.py v19 10` | 10-fold joint sparse GLM | 0.95035 | - |
| v25 | `v25_gpt2.py` | Label-first GPT-2 generative classifier: **not run** (benchmark: ~114 h on the RTX 3050) | - | - |
| v26 | `v26_realmlp.py` | RealMLP (pytabkit, GPU), no target encoding | 0.94747 | - |
| v27 | `v27_digit_cnn.py` | 1-D character/digit CNN (GPU), no target encoding | 0.94783 | - |
| v30 | `v30_stack.py` | Rank-logit LogReg stack (native-fold standardisation, C grid) of 10 models + zero-fraud zones | **0.95166** | **0.95128** |
| P4.0 | `p4_glm_only.py` | v28's pure 10-fold dense GLM as its own member | 0.95094 | - |
| v25 | `kaggle_v25_gpt2.py` (run on **Kaggle 2× T4**, 11.6 h, 4 epochs, 8 orders) | Compact-vocab label-first GPT-2 generative classifier, no TE | 0.94836 | - |
| v26b / v27b | `v26b_realmlp_keys.py`, `v27b_digit_cnn_seg.py` | Fold-1 pilots: 0.94806 (gate 0.9493) / 0.94585 (gate +0.0008 over v27) — both failed the gate | - | - |
| v31 | `v31_stack.py` | v30 pool + GLM-only (gate +0.00004, 4/5 folds), LogReg C=0.05 (GLM-only gets a **negative** weight); non-negative stacker 0.95158 | 0.95171 | - |
| **v32** | `v32_stack.py` | v31 pool + v25 GPT-2 (gate: +0.00009, 12/15 folds; GPT-2 coef +0.312, top non-negative weight 0.218) | **0.95180** | **0.95154** |
| v23 | `v23_stack.py` | Rank-logit LogReg stack (nested on 3 fresh splits) + zero-fraud zones | 0.95156 | 0.95166 |
| v34 | `v34_tree73.py` / `v34_stack.py` | 10-fold GLM-boost LightGBM passing 73 TE + 13 pair keys to trees; 13m stack | 0.95166 / 0.95188 | - |
| v35 / v37_glm | `v35_cb10_gpu.py`, `v35_tabm.py`, `v37_wide_glm.py` | 10f CatBoost GPU / 5f TabM / 10f wide pairwise sparse GLM (73,795 cols) | 0.95147 / 0.95004 / 0.95033 | - |
| v36 / v38 / v39 | `v36_pl_5fold.py`, `v38_pl10_xgb_gpu.py`, `v39_pl10_lgb_tree73.py`, `v39_stack.py` | Soft pseudo-label (`w=0.5`) 10f XGB GPU & LightGBM + 15m stack (`Z1–Z3`) | 0.95174 / 0.95176 / 0.95202 | 0.95162 |
| v40 / v41 | `v40_r2_pl10_xgb_gpu.py`, `v41_r2_pl10_lgb_tree73.py` | Round-2 pseudo-label (`w=0.5`) 10f XGB GPU & LightGBM | 0.95172 / 0.95174 | - |
| v42 / v43 / v46 | `v42_digit_attn.py`, `v43_modern_nca.py`, `v46_ftt_plr.py` | NO-TE Digit Self-Attention / ModernNCA / FTTransformerPLR | 0.94803 / 0.94943 / 0.94745 | - |
| v44 / v47 / v49 | `v44_stack.py`, `v47_stack.py`, `v49_stack.py` | 15–16m LogReg stacks (`Z1–Z3`; v44 `lr_C1.0`, v49 `lr_C0.2`) | 0.95203 / 0.95206 / 0.95207 | **0.95174** |
| **v50** | `v50_realmlp_fp.py` | RealMLP GPU 5f + recovered `20k` LogReg rule + `orig_te` + `1M` balance counts + 1st-decimal digits + Transaction Profiles | **0.95023** *(fold-$z$)* | **0.95064** *(vs v26 0.94939: **+0.00125**)* |
| v51 | `v51_stack.py` | Narrow 17m pool adding `v50_realmlp_fp` + `Z1–Z3` | 0.95209 | 0.95170 |
| **Fork V1** | Kaggle fork of `alexchilton` V43 (`GPU T4 x2`) | `submission_b504_wide05.csv` / `submission_best_z14.csv` + `v44` blends (`0.95652`, `0.95286`) | `0.95264` *(best_z14)* | **0.95681** / **0.95301** |
| **v53** | `v53_no_pl_wide_fp.py` | 62m non-PL wide stack (`fork40` + ours w/o `v39/v40` + `megayak_lm` + `weni_bpe`) + `Z1–Z4` | 0.95249 | **0.95236** |
| **v52** | `v52_wide_fp.py` | **64m wide honest stack** (ours incl. `v50_realmlp_fp` + PL + `fork40` + `megayak_lm` + `weni_bpe`) + `Z1–Z4` | **0.95256** | **0.95246** *(blend w/ `best_z14`: **0.95287**)* |
| v54 | `v54_tabm_fp.py` | TabM GPU 5f with the 20k rule + fingerprint features + 73 TE + `glm_z` | 0.94988 | - |
| **v55** | `v55_wide_fp_stack.py` | **225m wide honest stack** (208 public CC0 OOF banks + 17 own incl. v50, v54) `lr_C0.01` + `Z1–Z4`, 15-fold nested CV | **0.95275** | **0.95291** |
| v56 | `v56_r3_pl10_xgb_gpu.py` | Round-3 pseudo-label (`w=0.55`) 10f GLM-boost XGB GPU + 20k fingerprints (best single model; stack +0.00001 on split 0) | **0.95178** | - |
| v57 | `v57_r3_pl10_lgb_tree73.py` | Round-3 pseudo-label 10f LightGBM sibling of v56 | 0.95177 | - |
| v58 | `v58_wide_fp_stack.py` | 227m full-pool stack incl. v56/v57, `lr_C0.008` + `Z1–Z4`: +0.000016 over v55, 3/3 splits, but below the split spread (0.000043): **fails the gate**, not submitted | 0.95277 | - |
| v59 | `v59_meta_search.py` | Meta-learner search on the 227m pool: LogReg C grid, non-negative ridge, hill-climbing, shallow LightGBM, rank average: **none passes the gate**; LogReg stays best | 0.95277 (best, LogReg C0.005) | - |
| v59b | `v59b_zone_mining.py` | Validated zero-fraud tree zones beyond `Z1–Z4`: no leaf with 0 frauds and ≥ 2,000 rows exists | no change | - |
| v59c | `v59c_catboost_fp.py` | CatBoost GPU d6 (one-hot, no target statistics) + 20k fingerprints + original rows at w 0.5: fold-0 pilot 0.94317, stack +0.000013 < +0.00002: **stopped** | - | - |

`common.py` holds data loading, features and the shared CV runner. Every run appends to `results.csv` and writes `oof/` predictions plus `submissions/<version>.csv`.
`analysis.py` answers the original dataset's questions: feature importance, PR-AUC (0.514) and threshold tuning, AI-scam detection, authentication (`analysis_results.txt`).
`tune_lightgbm.py` is the settings search behind v4 (`tune_lightgbm_results.txt`).

Key milestone submissions are committed under `submissions/` (`v4`, `v7`, `v15`, `v23`, `v30`, `v31`, `v32`, `v44`, `v50`, `v52`, `v53`, `e2_clean_cbag`). Large raw datasets (`data/`, `orig_20k/`), OOF shards (`oof/`, `parts/`, `parts_v37/`, `keys_cache.npz`), and downloaded third-party model banks (`fork_v1_out/`, `pub_banks/`) are excluded in `.gitignore`.

## Reports & Guide

- [POSTMORTEM.md](POSTMORTEM.md): **what to do differently**, from the 2nd- and 41st-place write-ups and the forum (the false ceiling, wide zones, leaky members, missing model families, stacking, final selection), plus the late-submission experiment list. Section 5 holds the late-submission results (E1-E5) and the parked E6.
- [HANDOVER.md](HANDOVER.md): **final-day state and private outcome** (section 9: private vs public for every submission, the shake-up, takeaways) — the 2/2 picks and why, the honest CV ceiling (~0.9527) versus public-leaderboard fitting, the final-day gated experiments (v57–v59c, none beat v55) and the 20k multi-column match test (no leak).
- [PHASE5_REPORT.md](PHASE5_REPORT.md): **Latest summary (`v33`–`v53`)**, strategy reset, `20k` generator rule recovery, Fork V1 reproduction (`0.95681` / `0.95301`), `1M` fingerprint A/B proof (`v50_realmlp_fp +0.00125 LB`), `v52_wide_fp` (`0.95246` LB), and final `2/2` Kaggle picks.
- Earlier phase reports: [RUNBOOK_REPORT.md](RUNBOOK_REPORT.md) (`v1–v15`), [PHASE2_REPORT.md](PHASE2_REPORT.md) (`v16–v23`), [PHASE3_REPORT.md](PHASE3_REPORT.md) (`v24–v30`), [PHASE4_REPORT.md](PHASE4_REPORT.md) (`P4.0–v32`), [DIAGNOSTICS_REPORT.md](DIAGNOSTICS_REPORT.md), and [KAGGLE_RUN_INSTRUCTIONS.md](KAGGLE_RUN_INSTRUCTIONS.md).
- [guide/Credit_Card_Fraud_Beginner_Guide.md](guide/Credit_Card_Fraud_Beginner_Guide.md): a beginner's walkthrough of the iterations, dataset Q&A, and "Terms and techniques" (27 diagrams **embedded inside the file**; Part B6 covers v54-v59, the private result and the late experiments E1-E5). Rebuild with `python guide/build/build_guide.py` from `guide/build/guide_source.md`.
