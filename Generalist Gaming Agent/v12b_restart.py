"""Restart the trampoline patrol when the rendered game freezes."""
from gga.protocol import Action
from v12_trampoline import Agent as Patrol


class Agent(Patrol):
    def reset_game(self, info):
        super().reset_game(info)
        self.still_since = None
        self.last_picture = None

    def step(self, obs, tools):
        action = super().step(obs, tools)
        # Patrol decisions include positions even while the end overlay
        # obscures play. Other specialists may legitimately wait on a menu.
        if "positions" not in action.meta:
            self.last_picture = self.still_since = None
            return action
        if obs.image != self.last_picture:
            self.still_since = obs.elapsed_s
            self.last_picture = obs.image
        elif obs.elapsed_s - self.still_since >= 1.5:
            self.inward = [False, False]
            self.absent = 0
            self.last_picture = self.still_since = None
            return Action("press_key", {"key": "Escape", "hold_ms": 100},
                          {"event": "restart_frozen"})
        return action
