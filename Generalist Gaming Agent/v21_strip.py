"""Survey a vertical strip with regular brake, scan and thrust pulses."""
from gga.protocol import Action
from v20d_frontier import Agent as SurveyBase


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.pulse_due = 0

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("space probe" in desc and "discovery" in desc
                and "arrow" in controls and "scan" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.pulse_due:
            return Action("skip")
        self.pulse_due = obs.frame + 40
        return Action("sequence", {"steps": [
            {"keys": ["ArrowDown"], "duration_frames": 1},
            {"keys": ["ArrowUp"], "duration_frames": 1},
            {"keys": [], "duration_frames": 0},
        ]}, {"event": "scan_resume"})
