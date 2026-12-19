"""Fly a vertical survey with round trips to visible off-axis bodies."""
from gga.protocol import Action
from v20d_frontier import Agent as SurveyBase
import cv2
import numpy as np


def survey_bodies(im):
    crop = im[20:900:4,20:1580:4]
    mask = (crop.max(axis=2)>68).astype(np.uint8)
    items = []
    for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if n < 90 or min(w,h)<6:
            continue
        items.append(tuple(map(int,(x*4-780,y*4-480,w*4,h*4,n))))
    return items


def excursion(dx):
    # At cruise, a frame moves the probe about ten screen pixels.
    # Brake close to the target, then retrace the horizontal leg.
    travel = max(10, round((abs(dx)-110)/10))
    turn = "ArrowRight" if dx > 0 else "ArrowLeft"
    steps = []
    for count in (3, 6, 3):
        if count == 6:
            steps.append({"keys": ["ArrowDown"], "duration_frames": 1})
        for _ in range(count):
            steps.append({"keys": [turn], "duration_frames": 1})
            steps.append({"keys": [], "duration_frames": 1})
        steps.append({"keys": ["ArrowUp"], "duration_frames": travel})
    # The probe keeps moving during the last three rotation taps.
    steps[-8]["duration_frames"] -= 6
    steps[-1]["duration_frames"] = 1
    steps.append({"keys": [], "duration_frames": 0})
    return steps


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.pulse_due = 0
        self.turn_due = 0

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
        if self.pulse_due and obs.frame >= self.turn_due:
            im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
            if im is not None and im.shape[:2] == (1000, 1600):
                for x,y,w,h,n in survey_bodies(im):
                    if n < 500 or y <= -480 or y+h >= 400:
                        continue
                    # Estimate the centre of a partly clipped disc from its height.
                    dx = x + w//2
                    if x <= -780:
                        dx = x+w-h//2
                    elif x+w >= 780:
                        dx = x+h//2
                    if 260 <= abs(dx) <= 950 and -160 <= y+h//2 <= 0:
                        route = excursion(dx)
                        end = obs.frame + sum(step["duration_frames"] for step in route)
                        self.turn_due = end + 46
                        self.pulse_due = end + 34
                        return Action("sequence", {"steps": route},
                                      {"event":"detour", "dx":dx, "end":end})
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
        self.turn_due = obs.frame + 12
        return Action("sequence", {"steps": [
            {"keys": ["ArrowDown"], "duration_frames": 1},
            {"keys": ["ArrowUp"], "duration_frames": 1},
            {"keys": [], "duration_frames": 0},
        ]}, {"event": "scan_resume"})
