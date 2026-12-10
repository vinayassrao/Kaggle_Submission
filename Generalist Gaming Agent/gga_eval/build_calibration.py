"""Rebuild suite.json from the three frozen two-minute calibration runs."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import compat
import registry
from gate import MIN_SPEED

ROOT = Path(__file__).resolve().parent


def load_run(name, seeds, games):
    folder = ROOT / "runs" / f"cal_{name}_2m"
    rows = list(csv.DictReader((folder / "episodes.csv").open()))
    expected = {(game, seed) for game in games for seed in seeds}
    if len(rows) != len(expected) or {(r["game"], r["seed"]) for r in rows} != expected:
        raise ValueError(f"Incomplete {name} run")
    readings = defaultdict(dict)
    for row in rows:
        if float(row["minutes"]) != 2:
            raise ValueError(f"Unexpected duration in {name}")
        if (row["status"] != "ok" or row["action_errors"] != "0" or row["has_reader"] != "True"
                or not float(row["speed"] or 0) >= MIN_SPEED):
            continue
        game, seed = row["game"], row["seed"]
        if row["raw_best"]:
            value = float(row["raw_best"])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite reading for {name}/{game}/{seed}")
            readings[game][seed] = (value, "raw")
        else:
            episode = json.loads((folder / seed / game / "episode.json").read_text())
            reading = episode["reading"]
            if reading["state"] == "menu" and reading["value"] == 0:
                readings[game][seed] = (0, "menu")
    return readings


def assign_holdout(entries):
    # Allocate one third of each eligibility group, proportionally across genres.
    for eligible in (True, False):
        genres = defaultdict(list)
        for game, entry in entries.items():
            if (entry["source"] == "jam" and game != "jam_off_line"
                    and entry["scorable"] == eligible):
                genres[entry["genre"]].append(game)
        quotas = {genre: len(group) // 3 for genre, group in genres.items()}
        target = round(sum(map(len, genres.values())) / 3)
        order = sorted(genres, key=lambda g: (-(len(genres[g]) % 3), g))
        for genre in order[:target - sum(quotas.values())]:
            quotas[genre] += 1
        for genre, group in genres.items():
            ranked = sorted(group, key=lambda g: hashlib.sha256(("gga-v1/" + g).encode()).digest())
            for game in ranked[:quotas[genre]]:
                entries[game]["split"] = "holdout"


def main():
    compat.setup()
    games = registry.load_all()
    idle = load_run("idle", "a", games)
    agents = {name: load_run(name, "ab", games) for name in ("random", "explorer")}
    entries = {}
    for game, spec in sorted(games.items()):
        floor, basis = idle[game].get("a", (None, "no validated idle reading"))
        best = [(v, name + "/" + seed) for name, run in agents.items()
                for seed, (v, _) in run[game].items()]
        reference = None
        reason = "no validated active reading"
        if spec.split == "sample":
            floor = max(spec.scoring.get("floor", 0), floor or 0)
            basis = "host floor (default zero) combined with idle: " + basis
            reference = spec.scoring["reference"]
            reason = "published host reference"
        elif floor is None:
            reason = "no validated idle floor"
        elif best:
            peak = max(v for v, _ in best)
            if peak > floor:
                reference = 2 * peak
                reason = "2 x " + str(peak) + " from " + ", ".join(k for v, k in best if v == peak)
            else:
                reason = "validated active readings did not beat idle"
        entries[game] = dict(source=spec.split, genre=spec.genre, split="dev", floor=floor,
                             floor_basis=basis, reference=reference, reference_basis=reason,
                             scorable=reference is not None and game != "cavebots")
        if game == "cavebots":
            entries[game]["exclusion"] = "no local score reader"
    assign_holdout(entries)
    tmp = registry.SUITE_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"minutes": 2, "games": entries}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(registry.SUITE_JSON)


if __name__ == "__main__":
    main()
