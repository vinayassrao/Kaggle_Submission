"""Idle agent: presses nothing. Used to measure each game's floor (doing nothing must score 0)."""
from gga.protocol import Action


class Agent:
    def step(self, obs, tools):
        return Action("wait", {"duration_ms": 200})
