# Handover: Predicting Credit Card Fraud (S6E11), final day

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
