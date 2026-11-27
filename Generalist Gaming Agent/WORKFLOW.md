# Workflow: loops, graphs and gates

How work on this competition runs without supervision at each step. Adapted from "Loops and graphs:
how to stop babysitting" (technologiee.substack.com). The rules:
- every unit of work has a check that a program can evaluate and that can fail;
- work is split into nodes, and a step waits only for output it actually reads;
- gates decide by blast radius (how hard a mistake is to undo), never by confidence;
- a failure is returned as one unit with evidence, retried at most 3 times, then turned into a
  permanent constraint (CONSTRAINTS.md).

## 1. The graph

```
                 +--------------------------- learning edge: CONSTRAINTS.md ---------------------------+
                 v                                                                                      |
 [splitter] plan the iteration: one change, which games (DEV), which seeds, which episode length       |
     |                                                                                                  |
     v                                                                                                  |
 [worker] write/modify the agent (vN_*.py) --unit tests + gga.protocol.validate on synthetic frames-->  |
     |                                                                                                  |
     v                                                                                                  |
 [worker] run_suite.py on DEV games x seeds (one browser at a time)                                    |
     |                                                                                                  |
     v                                                                                                  |
 [gate: code]  gate.py run     -- red: rerun only the failed (game, seed) units (run_suite --redo)    |
     |                                                                                                  |
     v                                                                                                  |
 [gate: code]  gate.py compare -- paired test vs the current best on the same games and seeds  -------+
     |  green
     v
 [code] record: results.csv, README iterations table, commit
     |
     v  (milestones only)
 [gate: code]  HOLDOUT check (gate.py compare on HOLDOUT games)
     |
     v
 [HUMAN GATE] Kaggle submission / Kaggle GPU run: the user approves (irreversible: daily quota, GPU hours)
```

Edges are real dependencies only. Work that does not read a running job's output (writing the next
agent, readers, the replay viewer, documentation) proceeds while the job runs. Heavy jobs (browser
episodes, training) still run one at a time (16 GB RAM; see CLAUDE.md).

## 2. Loops: what "green" means for each node

| Node | Green (a program checks it) | Not a check |
|---|---|---|
| Reader | Reader value equals the number drawn on screen at >= 3 sampled frames (or lies between the readings before and after the frame); idle agent reads <= floor | "the reader returns a number" |
| Agent file | Imports; `step()` on synthetic observations returns actions that pass `gga.protocol.validate`; p99 decision time below its budget | "no exception was raised" |
| Suite run | `gate.py run`: every episode status `ok`, 0 refused actions, speed >= 0.95, a reader on every scored game | "the run finished" |
| Iteration | `gate.py compare`: mean paired difference over DEV games with 95% interval above 0 (and above the measured noise) | "the mean went up" |
| Final choice | HOLDOUT score, never the public LB | public LB rank |

## 3. Returns

A gate returns the failed **unit**, not the batch:

```
UNIT:     blarglike / seed b
VERDICT:  red
REASON:   speed 0.81 < 0.95
EVIDENCE: runs/cal_random_2m/b/blarglike/episode.json render_stats.speed
SCOPE:    rerun this episode only (run_suite --resume --redo blarglike:b); do not touch other games
```

- **Correction edge:** the unit goes back to the node that produced it (rerun one episode, fix one reader).
- **Retry cap: 3.** A unit that fails three corrections means the plan is wrong (a broken game, a
  wrong reader, a machine problem): stop and rethink instead of retrying.
- **Learning edge:** every failure with a cause becomes a line in `CONSTRAINTS.md`, read when planning
  each later iteration (the splitter), not buried in one script.

## 4. Gates by blast radius

| Lane | Examples | Gate |
|---|---|---|
| Reversible, contained | agent code, readers, a suite run, docs, local commits | automatic: deterministic checks above |
| Reversible, wide | registry/suite.json calibration (floors, references, DEV/HOLDOUT split), the scoring code | deterministic checks + rerun of affected baselines; the change is recorded with its reason |
| Hard to reverse | Kaggle submissions (5/day), Kaggle GPU runs (weekly quota), large installs, deleting runs, rewriting git history | **never automatic: the user approves** |

Evidence is read in this order: deterministic results, this run's trace (steps.jsonl), past failure
rate of the node (CONSTRAINTS.md), and only last any model's own assessment.

Measure the path, not only the answer: a better score with more refused actions, slower decisions or
lower render speed is investigated before it is accepted.
