"""Adaptive explorer with brief-directed input probes during static-screen recovery."""
from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import Explorer


class Agent(Explorer):
    def reset_game(self, info):
        super().reset_game(info)
        self.recovery_turn = 0
        self.probe_index = 0

    def _opener(self, obs, gray):
        keys = self.brief["keys"]
        if self.static_run < 3 or not keys:
            return super()._opener(obs, gray)
        self.recovery_turn += 1
        if self.recovery_turn % 2:
            return super()._opener(obs, gray)
        # A board waiting for a move can be just as still as a menu.
        # Release each key so games that react to keydown or keyup can advance.
        key = keys[self.probe_index % len(keys)]
        self.probe_index += 1
        return Action("press_key", {"key": key, "hold_ms": 150})
