"""Sustained reverse throttle control experiment."""
from gga.protocol import Action
from v18b_phase import Agent as TrailBase


class Agent(TrailBase):
    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("reverse" in desc and "car" in desc and "throttle" in controls
                and "steer" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        return Action("sequence", {"steps":[{"keys":["s"],"duration_frames":0}]},
                      {"event":"reverse"})
