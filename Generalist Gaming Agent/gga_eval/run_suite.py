r"""Run an agent on a list of games x seeds and score it on our scale.

    E:\envs\kaggle\Scripts\python.exe gga_eval\run_suite.py --agent gga_eval\agents\idle.py --games dev --seeds a,b --minutes 2

--games   all | sample | jam | dev | holdout | <comma list> | @file (one id per line)
--seeds   comma list of salts; each game is seeded as the evaluation does, GGA_SEED = crc32("salt:game").
          "default" = the harness's public default seed. Different salts = different runs (repeats).
--resume  skip (game, seed) pairs already in the run's episodes.csv
--redo    with --resume: replay these units anyway ("game:seed,..." or @file, e.g. @<run>/redo.txt written
          by gate.py run); each replay is counted in <run>/redo_count.json (gate.py's retry cap is 3)

One Agent (one process) plays every episode in order, as the evaluation keeps one Agent for all 32
games. Heavy: games run one at a time, in real time (about minutes + 0.3 min of wall time each).

Output (--out, default gga_eval/runs/<stamp>_<agent>):
  episodes.csv   one row per (game, seed): status, raw best, floor, reference, normalized score
  summary.csv    per game: mean and spread over seeds; summary.txt adds the overall mean and noise
  <seed>/<game>/ episode.json, steps.jsonl (see episode.py)
Normalization: (raw - floor) / (reference - floor) clipped to [0, 1], floor and reference from
gga_eval/suite.json (our calibration); a game without them is listed and left out of the mean.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compat  # noqa: E402

compat.setup()
import registry  # noqa: E402
from gate import MIN_SPEED  # noqa: E402

HERE = Path(__file__).resolve().parent
FIELDS = ["agent", "game", "seed", "minutes", "status", "steps", "action_errors", "raw_best", "floor",
          "reference", "score", "speed", "wall_s", "has_reader", "asset_revision"]


def select_games(spec: str, games: dict) -> list[str]:
    if spec.startswith("@"):
        ids = [l.strip() for l in Path(spec[1:]).read_text().splitlines()
               if l.strip() and not l.startswith("#")]
    elif spec in ("all", "sample", "jam"):
        ids = [g for g, s in games.items() if spec == "all" or s.split == spec]
    elif spec in ("dev", "holdout"):
        ids = [g for g in games if registry.meta(g).get("split") == spec]
    else:
        ids = spec.split(",")
    unknown = [g for g in ids if g not in games]
    if unknown:
        sys.exit(f"unknown games: {unknown}")
    return ids


def normalize(game: str, raw):
    """(score, floor, reference); score None when the game has no calibration yet."""
    m = registry.meta(game)
    if m.get("asset_revision", "") != registry.ASSET_REVISIONS.get(game, ""):
        return None, None, None
    floor, ref = m.get("floor"), m.get("reference")
    if not m.get("scorable", True) or raw is None or floor is None or ref is None or ref <= floor:
        return None, floor, ref
    return min(1.0, max(0.0, (raw - floor) / (ref - floor))), floor, ref


def score_episode(game: str, meta: dict):
    raw = meta.get("raw_best")
    reading = meta.get("reading") or {}
    if raw is None and reading.get("state") == "menu" and reading.get("value") == 0:
        raw = 0
    speed = (meta.get("render_stats") or {}).get("speed")
    if (meta.get("status") != "ok" or meta.get("action_errors") != 0 or not meta.get("has_reader")
            or speed is None or not float(speed) >= MIN_SPEED):
        raw = None
    return normalize(game, raw)


def _num(v):
    return None if v in ("", None) else float(v)


def summarize(rows: list[dict], out: Path) -> str:
    games = list(dict.fromkeys(r["game"] for r in rows))
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    table = []
    for g in games:
        sc = [_num(r["score"]) for r in rows if r["game"] == g and _num(r["score"]) is not None]
        raw = [_num(r["raw_best"]) for r in rows if r["game"] == g and _num(r["raw_best"]) is not None]
        table.append({"game": g, "n": len(sc),
                      "score_mean": round(statistics.fmean(sc), 4) if sc else "",
                      "score_sd": round(statistics.stdev(sc), 4) if len(sc) > 1 else "",
                      "raw_mean": round(statistics.fmean(raw), 2) if raw else "",
                      "raw_min": min(raw) if raw else "", "raw_max": max(raw) if raw else ""})
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["game", "n", "score_mean", "score_sd", "raw_mean", "raw_min", "raw_max"])
        w.writeheader()
        w.writerows(table)
    lines = [f"{'game':28} {'n':>2} {'score':>7} {'sd':>6} {'raw mean':>10} {'raw min':>8} {'raw max':>8}"]
    for t in table:
        lines.append(f"{t['game']:28} {t['n']:>2} {t['score_mean']!s:>7} {t['score_sd']!s:>6} "
                     f"{t['raw_mean']!s:>10} {t['raw_min']!s:>8} {t['raw_max']!s:>8}")
    scored = [t for t in table if t["score_mean"] != ""]
    if scored:
        lines.append(f"mean over {len(scored)} scored games: {statistics.fmean(t['score_mean'] for t in scored):.4f}")
    # one mean per seed over the games every seed scored: their spread is the run-to-run noise
    common = [t["game"] for t in scored if t["n"] == len(seeds)]
    per_seed = []
    for s in seeds:
        v = [_num(r["score"]) for r in rows if r["seed"] == s and r["game"] in common and _num(r["score"]) is not None]
        if common and len(v) == len(common):
            per_seed.append(statistics.fmean(v))
    if len(per_seed) > 1:
        sd = statistics.stdev(per_seed)
        lines.append(f"per-seed means over {len(common)} games: {', '.join(f'{v:.4f}' for v in per_seed)}; "
                     f"sd {sd:.4f}, standard error of the overall mean {sd / math.sqrt(len(per_seed)):.4f}")
    unscored = [t["game"] for t in table if t["score_mean"] == ""]
    if unscored:
        lines.append(f"not scored (no calibration yet, or no reader): {', '.join(unscored)}")
    return "\n".join(lines)


def main() -> None:
    from episode import run_episode
    from gga.agent_worker import AgentSession
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--games", default="dev")
    ap.add_argument("--seeds", default="default")
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--frames-every", type=float, default=None)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the agent process (repeatable)")
    ap.add_argument("--redo", default=None, help="game:seed units to replay (comma list or @file)")
    ap.add_argument("--label", default=None, help="agent name in episodes.csv (default: the file's stem)")
    a = ap.parse_args()
    for kv in a.env:                     # the agent process inherits the environment
        k, v = kv.split("=", 1)
        os.environ[k] = v
    games = registry.install()
    ids = select_games(a.games, games)
    agent = str(Path(a.agent).resolve())
    out = (Path(a.out).resolve() if a.out
           else HERE / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(agent).stem}")
    out.mkdir(parents=True, exist_ok=True)
    seeds = a.seeds.split(",")
    csv_path = out / "episodes.csv"
    rows = list(csv.DictReader(csv_path.open())) if (a.resume and csv_path.exists()) else []
    if any((r.get("asset_revision") or "") != registry.ASSET_REVISIONS.get(r["game"], "") for r in rows):
        sys.exit("The saved run uses a different game build. Use a new output folder.")
    if a.redo:
        spec = Path(a.redo[1:]).read_text().split() if a.redo.startswith("@") else a.redo.split(",")
        units = {tuple(u.split(":", 1)) for u in spec if u}
        rows = [r for r in rows if (r["game"], r["seed"]) not in units]
        counts_path = out / "redo_count.json"
        counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
        for g, s in units:
            counts[f"{g}:{s}"] = counts.get(f"{g}:{s}", 0) + 1
        counts_path.write_text(json.dumps(counts, indent=1))
    done = {(r["game"], r["seed"]) for r in rows}
    (out / "run.json").write_text(json.dumps({"agent": agent, "label": a.label, "env": a.env, "games": ids, "seeds": seeds, "minutes": a.minutes,
                                              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    todo = [(s, g) for s in seeds for g in ids if (g, s) not in done]
    print(f"{len(todo)} episodes of {a.minutes:g} min: about {len(todo) * (a.minutes + 0.35) / 60:.1f} h", flush=True)
    session = AgentSession(agent, str(out / "agent.log"))
    os.chdir(compat.GGA_ROOT)
    try:
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
            f.flush()                    # a resumed run's earlier rows reach the disk before any new game
            for i, (seed, g) in enumerate(todo):
                meta = run_episode(g, session, a.minutes, out / seed / g, None if seed == "default" else seed,
                                   a.frames_every)
                score, floor, ref = score_episode(g, meta)
                row = {"agent": a.label or Path(agent).stem, "game": g, "seed": seed, "minutes": a.minutes,
                       "status": meta.get("status"), "steps": meta.get("steps"),
                       "action_errors": meta.get("action_errors"), "raw_best": meta.get("raw_best"),
                       "floor": floor, "reference": ref, "score": None if score is None else round(score, 4),
                       "speed": (meta.get("render_stats") or {}).get("speed"), "wall_s": meta.get("wall_s"),
                       "has_reader": meta.get("has_reader"),
                       "asset_revision": registry.ASSET_REVISIONS.get(g, "")}
                row = {k: "" if v is None else v for k, v in row.items()}
                w.writerow(row)
                f.flush()
                rows.append(row)
                print(f"[{i + 1}/{len(todo)}] {seed} {g}: {row['status']} raw={row['raw_best']} "
                      f"score={row['score']} speed={row['speed']}", flush=True)
    finally:
        session.close()
    text = summarize(list(csv.DictReader(csv_path.open())), out)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
