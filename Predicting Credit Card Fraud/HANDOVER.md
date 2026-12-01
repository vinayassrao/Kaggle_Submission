# Handover: Predicting Credit Card Fraud (S6E11), final day and outcome

State as of **30 Nov 2026, 12:45 IST**. The competition closes **30 Nov 2026, 23:59 UTC (1 Dec 2026, 05:29 IST)**.

## 1. Final selection (2/2, set on Kaggle)

| Pick | File | Public LB | Role |
|---|---|---|---|
| 1 | `v55_wide_fp_stack` (submitted as `.zip`, same CSV) | **0.95291** | Honest pick: 225-model wide stack, 15-fold nested CV **0.95275** |
| 2 | `submission_b504_wide05.csv` (Fork V1) | **0.95681** | Second ticket: 0.95 × goodpjw2008 board model + 0.05 × wide stack |

The final rank uses the better **private** score of the two picks, so pick 2 can only help.

Change made today: `submission_best_z14.csv` (0.95301) was swapped out for `v55_wide_fp_stack`. Reasons:
- The public scores tie (0.95291 vs 0.95301; a 0.0001 gap is inside public-LB noise on 20% of the test rows).
- v55's pool contains z14's members plus ~185 more, and it has the higher cross-validated score.
- z14 has no out-of-fold file on disk, so it cannot be checked with the same CV protocol. Its 0.95264 figure comes from the fork's own setup.

To revert: tick `submission_best_z14.csv` and untick `v55_wide_fp_stack.zip` on the Submissions tab before the deadline.

## 2. The ceiling: why public scores far above ~0.953 are not reachable honestly

- **Honest ceiling.** Every CV-backed stack we built or reproduced lands at **0.9525–0.9528 nested CV** and **0.9524–0.9530 public**: v52 0.95256 / 0.95246, v55 0.95275 / 0.95291, z14 0.95264 / 0.95301. Adding 160+ more cross-author models moved CV by about +0.0002 in total, and the last additions (v54 TabM, v56 R3-PL XGB) each moved it by ≤ +0.00001.
- **What the 0.956–0.970 public scores are.** goodpjw2008's notebook "S6E11 | Board Model + RealMLP | LB 0.95687" states its gains are "measured on the public leaderboard only". Its "board model" fits one effect per test row to the public scores of 244 submitted files, then reorders rows along that fitted direction. The author says the file that CV supports is a different one ("step I"). Public scores only depend on the public 20% of rows, so this probing carries no information about the private 80%.
- **Leaderboard picture (30 Nov).** About 100 teams are tied at exactly 0.95687 (copies of that notebook), and the top public score is 0.97051. Our public rank is **#322**. Expect a large shake-up when the private scores appear. Teams whose public score came from probing should fall back towards the honest ceiling.
- **Expected private behaviour of b504.** Its board shift should carry little to no signal on private rows, so its private ordering should be close to the honest stack it started from, minus some reordering cost. That is why it is kept only as the second ticket, with v55 as the main pick.

## 3. What is on disk

- `oof/`: out-of-fold and test predictions for every iteration up to v56.
- `pub_banks/cached_wide_pool.npz` (832 MB): 208 de-duplicated public CC0 OOF/test pairs, aligned and rank-logit transformed (built by `pub_bank_loader.py`).
- `fork_v1_out/`: outputs of the Kaggle fork run (40 member OOFs plus all `submission_*.csv` variants).
- `submissions/v55_wide_fp_stack.csv`: the selected honest pick.
- `results.csv`: CV log through `v56_r3_pl10_xgb_gpu` (0.95178, best single model).

## 4. Unfinished work

| Job | State | Value |
|---|---|---|
| `v57_r3_pl10_lgb_tree73.py` | Stopped after fold 7 of 10 (checkpoints `oof/v57_r3_pl10_lgb_tree73_f0.npz` to `f7.npz`, last write 29 Nov 00:46 IST). The script skips folds whose checkpoint exists, so a rerun resumes at fold 8. | Low: the sibling v56 lifted the stack by +0.00001 on split 0. |
| `v58_wide_fp_stack.py` | Written, never run. Stacks the full pool (208 public + ours incl. v54, v56, v57 if present) on 15-fold nested CV and writes `submissions/v58_wide_fp_stack.csv`. | Low: expected ≤ +0.00002 CV over v55. |

### Offline runbook (no internet needed until the submit step)

Run from PowerShell, one job at a time (16.8 GB RAM):

```powershell
cd "E:\Kaggle\Predicting Credit Card Fraud"
E:\envs\kaggle\Scripts\python.exe v57_r3_pl10_lgb_tree73.py    # folds 8-9 + full refit
E:\envs\kaggle\Scripts\python.exe v58_wide_fp_stack.py         # 15-fold nested CV stack
```

Gate for replacing v55 with v58, both conditions required:
1. v58's printed "+Z1-4" nested CV beats **0.952754** by more than the spread of its three split scores.
2. Its public score (needs internet) is not below v55's 0.95291 by more than 0.0003.

If either fails, keep v55. Do not change picks based on public score alone.

## 5. Lessons

- On Playground data generated from a small original set, recovering the generator helped: a linear log-odds rule on the 20k original, balance-value reuse and first-decimal artefacts lifted RealMLP by +0.00276 CV and +0.00125 public (v26 → v50).
- Narrow stacks of correlated GLM+GBDT models saturate. Diversity across authors and model families moved CV much more than tuning did.
- Public-LB gains without a matching CV gain are a warning sign, not progress. The 0.95174 → 0.95681 jump came almost entirely from a public-LB-fitted file.
- Pseudo-label LightGBM with soft labels needs the two-row weighted encoding (`X_bin`, `y_bin`, `sw_bin`); `objective="binary"` treats any label > 0 as positive.

## 6. Multi-column match test against the 20k original (30 Nov, Step 0.5): no leak

`analysis_match20k.py` matched every train row to the original rows that share exact values on k columns (all 837 combinations of k = 2..6 drawn from account_balance_usd, amount_usd, velocity_score, merchant_risk_score, hours_since_last_txn, distance_from_home_km, merchant_category, time_of_day_hour, customer_age, card_age_months). Full table: `analysis/match20k_combos.csv`. Train base rate 1.670%.

| k | combos | median share of train rows matched | max share | best matched-to-fraud rate on ≥ 1,000 rows |
|---|---|---|---|---|
| 2 | 45 | 15.1% | 100% | 2.53% (lift 1.52, distance+customer_age, 1,422 rows) |
| 3 | 120 | 0.06% | 93.3% | 2.54% (lift 1.52, merchant_risk+category+hour, 1,967 rows) |
| 4 | 210 | 0.00% | 7.0% | none reach 1,000 rows |
| 5 | 252 | 0.00% | 0.04% | none |
| 6 | 210 | 0.00% | 0.00% | none |

- Train rows are not copies of original rows: at k ≥ 4 almost nothing matches, at k = 6 nothing does.
- Where matches exist (k = 2-3), matched-to-fraud rows have a fraud rate of at most ~2.5-3.1%, a lift of ~1.5x. That is what similar feature values give (the match lands in a fraud-like region), not a label leak. The only rates above 10% are on 2-3 rows.
- Conclusion: no match features built; the 20k original stays used only through the generator rule and fingerprints (v50).

## 7. Final-day experiments (30 Nov, Steps 1-4): nothing passed the gate

Gate: the same 3 x 5-fold splits (StratifiedKFold seeds 43/44/45), Z1-4 applied. A candidate must beat the baseline mean by more than the spread of its 3 split scores AND win at least 2 of 3 splits (`gate.py`; per-split scores in `analysis/split_scores.json`). The v55 reference refit on these splits gives 0.952731 / 0.952752 / 0.952780 = **0.952754**, matching v55 exactly.

| Step | Run | Mean (+Z1-4) | Gain vs v55 | Spread | Wins | Gate |
|---|---|---|---|---|---|---|
| 1 | v57 R3-PL LightGBM (single model) | CV 0.95177 | - | - | - | member only |
| 1 | v58 stack, 227 models, LogReg C 0.008 | 0.952771 | +0.000016 | 0.000043 | 3/3 | FAIL |
| 2a | LogReg C 0.005 / 0.01 / 0.02 / 0.002 | 0.952768 / 0.952767 / 0.952744 / 0.952702 | +0.000014 / +0.000013 / -0.000011 / -0.000052 | 0.000024-0.000071 | 3,3,0,0 | FAIL |
| 2b | Non-negative ridge (NNLS) | 0.93917-0.93927 | -0.0136 | | 0/3 | FAIL (suspiciously low; not debugged) |
| 2c | Greedy hill-climbing (4-7 members) | 0.952264 | -0.000491 | 0.000019 | 0/3 | FAIL |
| 2d | Shallow LightGBM on top-40 logits + raw | 0.952038 | -0.000717 | 0.000141 | 0/3 | FAIL |
| 2e | Rank average of 2a + 2d | 0.952578 | -0.000177 | 0.000067 | 0/3 | FAIL |
| 3 | Validated zero-fraud tree zones beyond Z1-4 | unchanged | 0 | | 0/3 | FAIL: no leaf with 0 frauds and >= 2,000 rows exists outside Z1-4 |
| 4 | CatBoost GPU d6 + 20k FP + original at w 0.5, fold-0 pilot | fold AUC 0.94317 | stack on fold-0 rows +0.000013 | | | STOP (needs >= +0.00002) |

- Adding more models or a different meta-learner moves the stack by at most ~+0.000016: the pool is saturated. LogReg on rank-logit members remains the best combiner.
- `submissions/v58_wide_fp_stack.csv`: 299,984 rows, ids aligned, no NaN, in [0, 1]; Spearman 0.99997 with v55, 0.98424 with b504 (v55 vs b504: 0.98427). Not submitted.

## 8. Final selection decision (30 Nov, 13:40 IST): unchanged, no submission used

Picks stay **v55_wide_fp_stack** (main, honest) + **submission_b504_wide05.csv** (second ticket). 0 of the 5 allowed submissions used today.
- No candidate passed the gate, so a "v60 from everything that passed" is v55 itself, already submitted (0.95291).
- v58 is the only stack with a higher nested CV. Its split-by-split gain over v55 is consistent (+0.000013 / +0.000016 / +0.000019 at C 0.008), but it is about 1/60 of the private-LB AUC sampling noise (~1e-3 on ~240k rows), and v58 ranks the test rows almost exactly like v55 (Spearman 0.99997). Submitting it would only measure public noise, and swapping picks has an expected effect of ~0. The gate rule decides: keep v55.

## 9. Private LB outcome (competition closed 1 Dec 2026, 05:29 IST)

**Final rank: #161 of 3,768 teams (top 4.3%), private AUC 0.94948** (from `v55_wide_fp_stack`), up 215 places from the final public rank. Winner: 0.95019 private (up 848 places from public).

### Our submissions, private vs public

| Submission | Kind | Public | Private | Selected |
|---|---|---|---|---|
| `blend_z14_60_v52_40.csv` | honest blend | 0.95287 | **0.94956** (best of ours) | no |
| `submission_best_z14.csv` | honest wide stack (fork) | 0.95301 | 0.94953 | no (swapped out 30 Nov) |
| `blend_z14_75_v44_25.csv` | honest blend | 0.95286 | 0.94953 | no |
| `v55_wide_fp_stack` | honest wide stack (ours) | 0.95291 | **0.94948** | **yes (counted)** |
| `v52_wide_fp.csv` | honest wide stack | 0.95246 | 0.94940 | no |
| `v53_no_pl_wide_fp.csv` | honest wide stack | 0.95236 | 0.94937 | no |
| `v51_stack.csv` / `v49_stack.csv` / `v44_stack.csv` | narrow stacks | 0.95170 / 0.95174 / 0.95174 | 0.94887 / 0.94886 / 0.94884 | no |
| `v50_realmlp_fp.csv` | single model | 0.95064 | 0.94753 | no |
| `blend_b504_85_v44_15.csv` | public-LB-fitted blend | 0.95652 | 0.94748 | no |
| `submission_b504_wide05.csv` | public-LB-fitted (board model) | **0.95681** | **0.94674** | yes |

### Was the ceiling call right?

- **Yes.** Every honest stack fell by about 0.0034 from public to private (the private 80% is simply harder) and kept its order. The public-LB-fitted files fell about 3x as far: b504 lost 0.01007 and finished 0.00274 *below* v55. Its public lead was entirely public-row fitting.
- **The public top collapsed.** Jason Seol, public #1 at 0.97051, finished **#1907** (0.94555). Dharun MK (public 0.96937) finished #190 (0.94945), below us. goodpjw2008, the author of the board model, finished #116 (0.94952) with an honest file, not the board file.
- **The swap from best_z14 to v55 was a coin flip that landed against us.** z14 scored 0.94953 private vs v55's 0.94948 (+0.00005). That is inside sampling noise (~1e-3), but the field is so tightly packed that 0.00005 is worth roughly 45-50 places (goodpjw2008 is #116 at 0.94952). The best file we ever made (`blend_z14_60_v52_40`, 0.94956) was never selected; its public score (0.95287) gave no hint of that.
- **Gap to the winner: 0.00071 private AUC.** Not reachable by adding more members to our pool: the final-day tests (sections 6-7) show the pool was saturated.

### Takeaways for future Playground competitions

1. Trust nested CV and ignore public-LB jumps that CV does not back. That rule moved us +215 places while public-LB-fitted teams fell hundreds or thousands.
2. Between near-tied honest candidates, prefer the one with a clean, matching CV record. When two are within noise, the choice is a coin flip; do not expect to call it.
3. Average near-tied honest stacks (a simple rank blend) rather than picking one: the blend was our best private file.

The comparison with the published solutions, and what to do differently, is in [POSTMORTEM.md](POSTMORTEM.md).

## 10. Late submissions after the close (1 Dec 2026)

Each POSTMORTEM lesson was tested with a gate fixed before running (`late_gate.py`: copy control, >= 4/5 folds, paired bootstrap, second split seed 7), then submitted only to record whether CV predicted private. Full table: [README.md](README.md) "Late submissions"; details: [POSTMORTEM.md](POSTMORTEM.md) section 5.

| Experiment | CV (S42) | Gate | Public | Private |
|---|---|---|---|---|
| E1a v55 rebuilt, no zones | 0.952691 | baseline | 0.95287 | 0.94948 |
| E1b v55 rebuilt, only mrs < 12.8 | 0.952716 | PASS | 0.95290 | 0.94951 |
| E1c Z1-Z4 re-derived in each fold | 0.952346 | FAIL | - | - |
| **E2 provenance-clean stack (69 of 225 members)** | 0.952068 | vs leaky v55: FAIL | 0.95222 | **0.94962** |
| E3 pairwise forward selection + E2 | 0.952033 | FAIL | 0.95220 | 0.94949 |
| E4 E2 + 24 GBDT group columns | 0.952090 | FAIL | - | - |
| E5 E2 + replica LM (8 epochs, AUC 0.931 alone) | 0.952070 | FAIL | - | - |

- **Main finding:** 126 of v55's 225 members were early-stopped or epoch-selected on the fold they are scored on. Dropping them lowered CV by 65e-5 and public by 69e-5 but raised private by 14e-5: v55's CV (and its public score) were inflated by that leak.
- The narrow zone helped (+3e-5 private, as CV said); the in-sample wide zones did not.
- Kaggle GPU used: 77 min on T4 x2 (E5 scoring). Local runs were stopped three times by low system memory; all resumed from checkpoints.

> **Parked for later (we will look at it when we have time):** E6, a self-supervised transformer pretrained on train + test (masked values) and then fine-tuned (2nd place's largest single gain, +7e-5; takes days), and the E5 label-last / label-anywhere LM variants. Run them on the provenance-clean E2 pool under the same gate (`late_gate.py`).
