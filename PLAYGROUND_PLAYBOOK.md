# Playground Playbook

Rules for every Kaggle Playground (and similar tabular) competition, learned the hard way. Read before starting; re-read before choosing final submissions. Each rule links to the post-mortem that produced it.

## Day 1: validation before models

1. **Use the community's fold split from the start.** Check the forum for the split most public OOF files use (S6E11: `StratifiedKFold(5, shuffle=True, random_state=42)` on the target, in file order). Save the fold ids to a file and never change them. Public OOF/test files built on that split become free, leak-free stack members.
2. **Run an adversarial validation** (train vs test AUC). If ~0.5, CV is a reliable guide.
3. **Write the improvement rule down before any experiment**, and apply it to every change:
   - beats a **copy control** (add a near-duplicate of an existing member; that alone reads a few e-6 to e-5);
   - better on at least 4 of 5 folds;
   - positive in a paired bootstrap (95%);
   - holds on a **second split** (e.g. seed 7) for anything fitted on OOF (stackers, zones, blends).
4. **Keep a run log** (one row per change: what changed, OOF, fold scores, public if submitted, keep/drop).

## Data

5. **Look for the generator's fingerprints.** Synthetic Playground data repeats exact values and digit patterns with their own target rates. In-fold target encoding of exact values and digits, then a GLM, then 2–4-leaf trees on top, beat every deep model family in S6E11.
6. **Find out how the data was generated.** If rows were written by a language model label-first (GReaT-style), label-first LMs approximate the ideal scorer; that decides which families are worth training.
7. **Use an original dataset as features, not rows.** Recovered rules and value matches helped (+0.0019 private); appending original rows to training hurt others.
8. **Test leak hypotheses directly** (e.g. multi-column exact matching) before building on them.

## Models

9. **Price a family before training more of it.** Measure what the 1st, 2nd, 3rd member of a family add to the stack; stop when the curve flattens.
10. **Diversity beats strength.** A slightly weaker member with low rank correlation to the stack is worth more than another strong, similar one. Families that paid off in S6E11: GLM-boost, label-first LMs (including a "replica" LM trained only on the original data), self-supervised transformers pretrained on train + test, many cheap GBDTs folded into group-average columns, target encodings at several smoothing strengths.
    - *Tested (S6E11 E4):* a 48-model GBDT bank folded into 24 group columns added +2.2e-5 / +4.7e-5 (two splits) to a clean 69-member stack, beating a copy control, but not certifiable on 5 folds (3/5 folds). The weaker plain-GBDT half carried the gain; the stronger GLM-init half, similar to existing members, added little. Expect gains of a few e-5 from more of an existing family; certify them with a second split or more seeds, or move to a new family.
    - *Tested (S6E11 E5):* a "replica" LM trained only on the original rows (another team's largest member) scored 0.931 alone but added +0.2e-5, below the copy control, to a pool that already had competition-tuned label-first LMs. A family's value is pool-specific: price it on your pool before spending GPU hours on its variants. When scoring a model trained on a small original set directly, stop early: 60 epochs memorised 20k rows (AUC 0.690), 8 epochs gave 0.931.
11. **"The stack stopped improving" means the pool is saturated, not the data.** Change the kind of model before concluding there is a ceiling.

## Stacking

12. **Provenance-check every public member** row by row: same fold split, no 10-fold members, no early stopping on the scored fold. Other-split members leak into the stacker's CV and into anything fitted on OOF (distillation, zones, blends).
    - *Confirmed by experiment (S6E11 E2):* the clean pool (69 of 225 members) had 65e-5 **lower** CV and a lower public score, yet 14e-5 **higher** private than the leaky pool. A leaky pool's CV can be wrong by ~8e-4, and the public board can agree with it. Never compare a clean pool's CV with a leaky pool's; clean first, then compare.
    - What to look for in the code: `eval_set=[(X_valid_fold, y_valid_fold)]` with early stopping (the common public GBDT recipe); neural nets given the scored fold as `X_val` (pytabkit RealMLP keeps the best epoch by default, `use_best_epoch=True`, even with `use_early_stopping=False`); stack outputs used as members. GLMs and EBMs (internal validation split) are safe by construction.
    - Check every shipped fold-id file against your split as a partition, and run a fold-signature test (variance of per-fold OOF means vs. a control split) on members without one.
13. **Stacker:** logistic regression on rank-logit (or probit-rank) members, solved to convergence (check the gradient). Group-penalise families of near-duplicates.
    - *Tested (S6E11 E2/E3):* averaging over a C grid gave nothing over the best single C (-0.9e-5, noise). Pairwise forward selection with a strict bootstrap check stopped at 4-5 members and lost to the logistic stacker (alone -15e-5; 65/35 blend -3.5e-5 CV, -13e-5 private). Try them, but only keep them if they pass the gate.
    - Do not use a least-squares stacker (non-negative ridge / NNLS) for a rare binary target. It is a corner-solution trap, not a bug: S6E11 scored 0.939. If you need non-negative weights, use a logistic loss.
14. **Zero-target zones must be derived inside each fold.** Thresholds found on the full training set and "validated" on it are in-sample. Keep only zones that stay pure in every fold (S6E11: one narrow zone survived; the wide public zones lost ~30e-5 in-fold).
    - *Confirmed by experiment (S6E11 E1):* the wide zones read +5.2e-5 in-sample but scored 0 on private; derived in-fold they lose 34.5e-5. The narrow zone (`mrs < 12.8`, pure in every fold) passed the gate at +2.5e-5 and gained +3e-5 on private.

## The public leaderboard

15. **The public board is a sanity check, not a target.** Public gaps under ~0.0005 are noise. Track the steady public − CV offset of honest files; a file far above that offset is fitted to the public rows.
16. **Never fork, blend with or select "board model", "ladder" or "probe" notebooks**, or any public file whose score has no CV behind it. Read the notebook's own text: "measured on the public leaderboard only" means it will not survive private.
17. **Watch the leaderboard's shape.** Hundreds of identical scores, or brand-new accounts at the top, signal copied public-fitted files.

## Final selection

18. **Choose finals by CV only.** Pick the best-CV honest stack, and as the second pick a *different* honest approach (or a rank-blend of near-tied honest stacks), never a public-fitted file.
19. **Near-ties are coin flips; blend them instead of picking one.**
20. **Lock the selection hours before the deadline.** No last-minute swaps on public scores.

## Time

21. **Start stacking in the first days**, with public OOF banks on the shared split, and spend the remaining time adding *different* members. Single-model polishing pays far less.
22. **Keep docs light during the competition** (run log + README table); write reports and guides afterwards.

---
Source post-mortems: [Predicting Credit Card Fraud (S6E11)](Predicting%20Credit%20Card%20Fraud/POSTMORTEM.md). Rules 10, 12, 13 and 14 were tested with late submissions there (section 5); open item for later: E6, a self-supervised transformer pretrained on train + test.
