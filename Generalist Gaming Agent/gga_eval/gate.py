r"""Deterministic gates for suite runs and agent comparisons (WORKFLOW.md).

    python gga_eval\gate.py run gga_eval\runs\<run>                 # is every episode a valid measurement?
    python gga_eval\gate.py compare gga_eval\runs\<new> gga_eval\runs\<best> [--games dev]

`run` checks each (game, seed) unit: status ok, no refused actions, render speed >= 0.95, a reader
on the game. Each failure is printed as UNIT / VERDICT / REASON /
EVIDENCE / SCOPE, and the units to rerun are written to <run>/redo.txt (use: run_suite --resume
--redo @<run>/redo.txt). A unit that has already been redone 3 times is reported as PLAN, not rerun.

`compare` pairs two runs by (game, seed) on the games both scored: mean paired difference with a 95%
t interval over games (seed-averaged per game). Green only if the interval's lower bound is above 0.
Exit status: 0 green, 1 red.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

MIN_SPEED = 0.95
RETRY_CAP = 3


def _rows(run: Path) -> list[dict]:
    return list(csv.DictReader((run / "episodes.csv").open()))


def _num(v):
    return None if v in ("", None) else float(v)


def gate_run(run: Path) -> bool:
    rows = _rows(run)
    redo_log = run / "redo_count.json"
    counts = json.loads(redo_log.read_text()) if redo_log.exists() else {}
    failures = []
    for r in rows:
        unit = f"{r['game']}:{r['seed']}"
        reasons, evidence = [], f"{run / r['seed'] / r['game'] / 'episode.json'}"
        if r["status"] != "ok":
            reasons.append(f"status {r['status']}")
        if _num(r["action_errors"]) not in (None, 0.0):
            reasons.append(f"{r['action_errors']} refused actions")
        speed = _num(r["speed"])
        if speed is None or speed < MIN_SPEED:
            reasons.append(f"speed {speed} < {MIN_SPEED}")
        if r.get("has_reader") not in ("True", "true", "1"):
            reasons.append("no reader (not scored)")
        if reasons:
            failures.append((unit, reasons, evidence))
    redo, plan = [], 0
    for unit, reasons, evidence in failures:
        fixable = [x for x in reasons if not x.startswith("no reader")]
        tries = counts.get(unit, 0)
        verdict = "red" if fixable and tries < RETRY_CAP else ("PLAN" if fixable else "excluded")
        print(f"UNIT:     {unit}\nVERDICT:  {verdict}\nREASON:   {'; '.join(reasons)}\nEVIDENCE: {evidence}")
        if verdict == "red":
            redo.append(unit)
            print(f"SCOPE:    rerun this episode only (attempt {tries + 1} of {RETRY_CAP})\n")
        elif verdict == "PLAN":
            plan += 1
            print(f"SCOPE:    failed {tries} reruns: the plan is wrong for this unit (game, reader or machine); "
                  "record it in CONSTRAINTS.md\n")
        else:
            print("SCOPE:    left out of scored means until a reader exists\n")
    (run / "redo.txt").write_text("\n".join(redo) + ("\n" if redo else ""))
    ok = len(rows) - len(failures)
    print(f"{ok} of {len(rows)} units green; {len(redo)} to rerun (redo.txt)")
    return not redo and not plan


def _t975(df: int) -> float:
    z = 1.959963985
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def gate_compare(new: Path, best: Path, games: set | None) -> bool:
    def per_game(run):
        out = {}
        for r in _rows(run):
            s = _num(r["score"])
            if s is not None and r["status"] == "ok" and (games is None or r["game"] in games):
                out.setdefault(r["game"], {})[(r["seed"], r.get("asset_revision") or "")] = s
        return out
    a, b = per_game(new), per_game(best)
    common = sorted(g for g in a if g in b and set(a[g]) & set(b[g]))
    if len(common) < 5:
        print(f"VERDICT: red\nREASON:  only {len(common)} games scored by both runs (need >= 5)")
        return False
    d = []
    for g in common:
        seeds = sorted(set(a[g]) & set(b[g]))
        d.append(statistics.fmean(a[g][s] for s in seeds) - statistics.fmean(b[g][s] for s in seeds))
    mean, n = statistics.fmean(d), len(d)
    half = _t975(n - 1) * statistics.stdev(d) / math.sqrt(n)
    green = mean - half > 0
    worst = sorted(zip(d, common))[:3]
    print(f"VERDICT:  {'green' if green else 'red'}")
    print(f"REASON:   mean paired difference {mean:+.4f}, 95% interval [{mean - half:+.4f}, {mean + half:+.4f}] "
          f"over {n} games; better in {sum(x > 0 for x in d)}, worse in {sum(x < 0 for x in d)}")
    print(f"EVIDENCE: {new / 'episodes.csv'} vs {best / 'episodes.csv'}; largest losses: "
          + ", ".join(f"{g} {x:+.3f}" for x, g in worst))
    return green


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("new", type=Path)
    c.add_argument("best", type=Path)
    c.add_argument("--games", default=None, help="dev | holdout | comma list (default: all scored)")
    a = ap.parse_args()
    if a.cmd == "run":
        sys.exit(0 if gate_run(a.run) else 1)
    games = None
    if a.games in ("dev", "holdout"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import registry
        data = json.loads(registry.SUITE_JSON.read_text())["games"]
        games = {g for g, m in data.items() if m.get("split") == a.games}
    elif a.games:
        games = set(a.games.split(","))
    sys.exit(0 if gate_compare(a.new, a.best, games) else 1)


if __name__ == "__main__":
    main()
