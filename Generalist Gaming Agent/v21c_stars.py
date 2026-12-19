"""Survey a vertical strip with regular brake, scan and thrust pulses."""
import cv2
import numpy as np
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
        # After a win the stars and planets fade, leaving the probe and
        # caption. Never scan again while the surrounding field is blank.
        gray = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return Action("skip")
        h, w = gray.shape
        field = gray[h//30:h*7//8, w//40:-w//40]
        field[h//3:h*2//3, w//3:w*2//3] = 0
        if np.count_nonzero(field > 32) < 12:
            self.pulse_due = obs.frame + 20
            return Action("skip", {}, {"event": "empty_field"})
        self.pulse_due = obs.frame + 40
        return Action("sequence", {"steps": [
            {"keys": ["ArrowDown"], "duration_frames": 1},
            {"keys": ["ArrowUp"], "duration_frames": 1},
            {"keys": [], "duration_frames": 0},
        ]}, {"event": "scan_resume"})
