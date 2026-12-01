# Phase 5 Report: Post-Phase 4 Expansion, Strategy Reset & Live LB Breakthrough (`v33`–`v53`)

> **Update, 1 Dec 2026:** final result #161 of 3,768 (private 0.94948). Late experiments E1-E5 and the best file of the project (`e2_clean_cbag`, private 0.94962): see [README.md](README.md) "Late submissions" and [POSTMORTEM.md](POSTMORTEM.md) section 5. Parked for later: E6 (self-supervised transformer).

> **Scope:** Covers all work after [PHASE4_REPORT.md](PHASE4_REPORT.md) (`v33` through `v53`), the `20k` generator rule recovery, reproduction of the public `0.9550` notebook (`0.95681` / `0.95301` live LB), `1M` fingerprint modeling (`v50_realmlp_fp` -> `+0.00125` LB), and our updated `2/2` Kaggle selections (**#215** at `0.95681`, vs prior #1046 at `0.95174`).

---

## 1. Local Iteration Progression (`v33`–`v51`, Logged in `results.csv`)

| Iteration | Script | Key Change | CV AUC | Public LB |
|---|---|---|---|---|
| `v34_glm_lgb10_tree73` | `v34_tree73.py` | Pass `73` TE + `13` pair keys into 10-fold LightGBM trees | `0.95166` | — |
| `v34_stack` | `v34_stack.py` | 13-member stacker | `0.95188` | — |
| `v35_cb10_gpu` | `v35_cb10_gpu.py` | 10-fold GLM-boosted GPU CatBoost (`depth=4`) | `0.95147` | — |
| `v35_tabm` | `v35_tabm.py` | `TabM_D_Classifier` GPU (`73` TE + `glm_z`) | `0.95004` | — |
| `v36_pl_lgb5_tree73` | `v36_pl_5fold.py` | Pseudo-label (`w=0.5`) 5-fold LightGBM (`tree73`) | `0.95145` | — |
| `v36_stack` | `v36_stack.py` | 14-member stacker | `0.95193` | — |
| `v37_wide_glm_10f` | `v37_wide_glm.py` | Wide pairwise sparse L2 GLM (`73,795` cols + `146` TE) | `0.95033` | — |
| `v38_pl10_xgb_gpu` | `v38_pl10_xgb_gpu.py` | 10-fold PL (`w=0.5`) GLM-boost XGBoost GPU (`teacher 0.95159`) | `0.95174` | — |
| `v39_pl10_lgb_tree73` | `v39_pl10_lgb_tree73.py` | 10-fold PL (`w=0.5`) GLM-boost LightGBM (`teacher 0.95166`) | `0.95176` | — |
| `v39_stack` | `v39_stack.py` | 15-member stacker (`Z1–Z3`) | `0.95202` | `0.95162` |
| `v40_r2_pl10_xgb_gpu` | `v40_r2_pl10_xgb_gpu.py` | Round-2 PL XGBoost GPU (`lg4`, 3 seeds) | `0.95172` | — |
| `v41_r2_pl10_lgb_tree73` | `v41_r2_pl10_lgb_tree73.py` | Round-2 PL LightGBM (`tree73`, 3 seeds) | `0.95174` | — |
| `v42_digit_attn` | `v42_digit_attn.py` | NO-TE Conv1d + 2L 4-head Self-Attention (`70` slots, `bf16`) | `0.94803` | — |
| `v43_modern_nca` | `v43_modern_nca.py` | ModernNCA (`PLR` + softmax neighbor attention, `12x` bag) | `0.94943` | — |
| `v44_stack` | `v44_stack.py` | 15-member stack (`lr_C1.0` + `Z1–Z3`) | `0.95203` | `0.95174` |
| `v45_xgb_raw_pl10_gpu` | `v45_xgb_raw_pl10_gpu.py` | NO-TE GPU XGB (`raw + eng + 36dkeys + 60cnt`, R2 PL) | `0.94163` | — |
| `v46_ftt_plr` | `v46_ftt_plr.py` | NO-TE `FTTransformerPLR` (`49` PLR nums + `38` cats, `d=48`) | `0.94745` | — |
| `v47_stack` | `v47_stack.py` | 16-member stack (`+ v46_ftt_plr`) | `0.95206` | — |
| `v48_xgb_lg4_note_pl10_gpu` | `v48_xgb_lg4_note_pl10_gpu.py` | Clean NO-TE GPU XGB `lg4/4/5` (zero high-card digit keys) | `0.94913` | — |
| `v49_stack` | `v49_stack.py` | 16-member stack (`lr_C0.2` + `Z1–Z3`) | `0.95207` | `0.95174` |

*(Also prepared `kaggle_v37_smollm2.py` / `s6e11_v37_smollm2_v4.ipynb` for SmolLM2 generative scoring on Kaggle `GPU T4 x2`.)*

**Diagnosis of the `0.95174` LB Plateau:** Between `v23` (`0.95166` LB) and `v49` (`0.95174` LB), nested CV climbed from `0.95156` to `0.95207`, but Public LB moved by only `+0.00008`. The stacker was saturating inside a narrow `16`-model pool heavily dominated by collinear GLM+GBDT residuals, missing both the `20k` generator mechanics and true cross-author wide diversity.

---

## 2. Strategy Reset & Four Ordered Deliverables

### Deliverable 1 — External Public Data Allowed
- **Competition Rule (`Section 2.6a/b — EXTERNAL DATA AND TOOLS`):** External data (`uditjain13/credit-card-fraud-detection-2026`, `20,000` rows × `26` cols, `339` frauds = `1.695%`, `CC0-1.0`) is explicitly permitted provided it is publicly available to all participants at no cost.
- `gen.py` is not published on Kaggle alongside the `20k` dataset.

### Deliverable 2 — Public `0.9550` Notebook Forked, Verified & Blended with `v44`
- Forked `alexchilton/credit-card-fraud-lb-0-9550-shallow-tree-stack` (`V43`) and executed `Version 1` (`GPU T4 x2`, `2h 32m 25s`, Run `374957606`, `117` outputs).
- Live Public LB results:
  - **`submission_b504_wide05.csv`:** **`0.95681` Public LB** (`0.95 * goodpjw2008 board-model-realmlp + 0.05 * wide_stack` with `Z1–Z4`; lifted rank from `#1046` to **`#215`**).
  - **`blend_b504_85_v44_15.csv`:** **`0.95652` Public LB** (`0.85 * b504 + 0.15 * v44_stack` rank-logit; `+0.00478` over `v44`).
  - **`submission_best_z14.csv`:** **`0.95301` Public LB** (pure honest `~167+`-member cross-author wide stack + `busyaprime 53` + `DavutKursun` + `Weni 7` + `Z1–Z4`; `0.952635–0.952666` held-out CV).
  - **`blend_z14_75_v44_25.csv`:** **`0.95286` Public LB** (`0.75 * best_z14 + 0.25 * v44_stack` rank-logit; `+0.00112` over `v44`).

### Deliverable 3 — Recovered `20k` Generator Rule & `1M` Fingerprints
Auditing `credit_card_fraud_2026.csv` against the `700k`/`300k` competition tables confirmed:
1. **Parametric Linear Log-Odds Backbone:** Scaled `LogisticRegression` hits **`0.94521` 5-fold CV** (`logloss=0.04866`) on the `20k` source data, beating `EBM(0)=0.94113`, `MLP=0.93715`, `LightGBM=0.92819`, and `DecTree=0.83143` (and scores `0.93435` zero-shot on all `700k` train rows).
2. **Smooth Continuous Effects + Additive Regime Steps:** Decile residuals against linear `LogReg` are near zero (`<= 0.0042`) across `merchant_risk_score`, `velocity_score`, `amount_usd`, `account_balance_usd`, and `distance_from_home_km`, plus regime steps at `time_of_day_hour 1..5` (`2.25%–4.02%` vs `~1.2%`) and `hours_since_last_txn < 1h` (`2.95%`).
3. **Structural Inter-Feature Rules:** `merchant_risk_score` anchors on `merchant_category` (`~32.0` base vs `Electronics 49.9`, `Gaming 57.5`, `Gift Cards 67.6`, `Crypto Exchange 73.8`, `R²=0.4247`, residual corr `y=+0.07686`); `velocity_score` grows `~+4.3`/unit with `txn_count_last_24h` and `hours_since_last_txn` (`R²=0.6059`, residual corr `y=+0.05992`).
4. **CTGAN/Synthetic Artifacts on `1M` Competition Rows:**
   - Risk flags are `2–5x` rarer (`is_foreign_transaction` `6.2% -> 1.7%`, `used_vpn` `8.8% -> 3.4%`, `ip_country_mismatch` `5.8% -> 1.6%`).
   - `19,260` unique `20k` `account_balance_usd` values exact-match **`593,794` train rows (`84.8%`)** and **`254,622` test rows (`84.9%`)** (`corr(cnt_tr, cnt_te) = 0.98444`) with a `+0.424 pp` target echo (`1.665% -> 2.089%` vs `+0.062 pp` at `+$0.01`).
   - 1st-decimal digit concentration ratios of `1.74x` (`hours_since_last_txn`) and `1.76x` (`velocity_score`).
   - Structural zero-fraud regions **`Z1–Z4`** covering **`39,149` train rows (`0` frauds)** and **`16,730` test rows** (`merchant_risk_score < 13.1`, `velocity_score <= 4.1 & mrs <= 20`, clean-flag low-velocity/risk bands).

### Deliverable 4 — `1M` Features Built, Stacked & Verified on Live LB
Features engineered in [v50_realmlp_fp.py](v50_realmlp_fp.py) (`orig_logit`, 13 smoothed `orig_te_*` lookups, `full_bal_cnt`, 5 `d1_*` 1st-decimal categories, 9 `Transaction Profiles` conditional means, `73` TE + `glm_z`) and expanded stacks in [v52_wide_fp.py](v52_wide_fp.py) / [v53_no_pl_wide_fp.py](v53_no_pl_wide_fp.py):

| Run / File | Setup | CV AUC | Public LB | Live LB Delta |
|---|---|---|---|---|
| `v26_realmlp.csv` | Baseline `RealMLP` 5f (no `20k`/FP features) | `0.94747` | `0.94939` | baseline |
| `v50_realmlp_fp.csv` | **Same `RealMLP` 5f + `20k` rule + `1M` fingerprints** | `0.95023` *(fold-$z$)* | **`0.95064`** | **`+0.00125`** |
| `v51_stack.csv` / `v51_fixed_stack.csv` | Narrow `17`m pool adding `v50_realmlp_fp` | `0.95209` | `0.95170` | `-0.00004` vs `v44` |
| `v53_no_pl_wide_fp.csv` | `62`m non-PL wide stack (`fork40` + ours w/o `v39/v40` PL + `megayak_lm` + `weni_bpe`) + `Z1–Z4` | `0.95249` | **`0.95236`** | `+0.00062` vs `v44` |
| `v52_wide_fp.csv` | **64-model wide honest + `v50_realmlp_fp` + `PL` + `megayak_lm` + `weni_bpe` + `Z1–Z4`** | **`0.952565`** | **`0.95246`** | **`+0.00072` vs `v44`** |
| `blend_z14_60_v52_40.csv` | `0.60 * best_z14 + 0.40 * v52_wide_fp` rank-logit blend | — | **`0.95287`** | `+0.00113` vs `v44` |

*(Dropping `v39/v40` pseudo-labelled models in `v53` cost `-0.00010` LB (`0.95246 -> 0.95236`), confirming our PL tree models add genuine LB value once combined with diverse cross-author models.)*

---

## 3. Selected Final Submissions (`2/2` Checked on Kaggle)
1. **`submission_b504_wide05.csv` (`0.95681` Public LB)** — Highest Public LB standing (**#215**, vs #1 `0.97051`).
2. **`submission_best_z14.csv` (`0.95301` Public LB)** — Strongest pure CV-backed wide stack (`0.952635–0.952666` OOF) as a shakeup-resistant Private LB hedge (`Spearman(b504, z14) = 0.98483`).
