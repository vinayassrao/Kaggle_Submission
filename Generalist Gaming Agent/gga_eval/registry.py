"""One registry for every game we can play locally: the host's sample games and the jam test set.

The harness reads one games.json and serves one assets/ root. Here the root is the whole data/
folder (both datasets sit under it), entries and reader paths are made relative to it, and
gga.game / gga.browser / gga.spec are pointed at this registry (install()). Nothing under data/
is edited.

Our own per-game calibration (split, floor, reference and how each was measured) lives in
gga_eval/suite.json and is read by meta(); the harness only ever sees the briefs.
"""
from __future__ import annotations

import dataclasses
import json
from functools import lru_cache
from pathlib import Path

from compat import COMP

DATA = COMP / "data"
HOST = DATA / "generalist-gaming-agent"
JAM = DATA / "gga-open-jam-games-test-set" / "data" / "extra_games"
SUITE_JSON = Path(__file__).resolve().parent / "suite.json"
ASSET_REVISIONS = {"rogue_reversal": "stylesheet-v2"}
JAM_RENAME = {"off_line": "jam_off_line"}       # the jam copy of the host's sample game
PLACEHOLDER = {"metric": "reader_value", "direction": "maximize", "reference": 1.0}


@lru_cache(maxsize=1)
def load_all() -> dict:
    from gga import spec
    games = {}
    for gid, s in spec.load_games(HOST / "games.json").items():
        games[gid] = dataclasses.replace(s, entry=f"generalist-gaming-agent/assets/{s.entry}",
                                         split="sample")
    for gid, s in spec.load_games(JAM / "games_extra.json").items():
        new = JAM_RENAME.get(gid, gid)
        # the harness needs a scoring block to normalize; we normalize ourselves from raw values
        games[new] = dataclasses.replace(s, id=new, entry=f"gga-open-jam-games-test-set/data/extra_games/{s.entry}",
                                         split="jam", scoring=PLACEHOLDER)
    return games


def jam_info(gid: str) -> dict:
    """The jam dataset's own row (licence, source, its idle/reference estimates)."""
    raw = json.loads((JAM / "games_extra.json").read_text())["games"]
    inverse = {v: k for k, v in JAM_RENAME.items()}
    return raw[inverse.get(gid, gid)]


def meta(gid: str) -> dict:
    """Our calibration for a game: split, floor, reference, reference_basis (empty if none yet)."""
    if not SUITE_JSON.exists():
        return {}
    return json.loads(SUITE_JSON.read_text())["games"].get(gid, {})


def install() -> dict:
    """Point the harness at data/ and this registry, register the readers; returns the registry."""
    from gga import browser, game, spec
    import readers
    spec.ASSETS = browser.ASSETS = DATA
    game.load_games = load_all
    readers.install()
    return load_all()
