"""Calibration agent: the public CPU baseline's adaptive explorer alone (its sample-game specialists
removed), so it plays every game with one general policy. Code in external/cpu_explorer.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "external"))
from cpu_explorer import Explorer  # noqa: E402

from gga.protocol import Action  # noqa: E402


class Agent:
    def __init__(self):
        self.explorer = Explorer()

    def step(self, obs, tools):
        try:
            return self.explorer.step(obs, tools)
        except Exception as exc:          # as the notebook's router: never let an error cost a turn
            print("explorer failed:", exc, flush=True)
            return Action("skip", {})
