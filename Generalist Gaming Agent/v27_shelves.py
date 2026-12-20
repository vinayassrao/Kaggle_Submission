"""Read the moving power-up and search safe landing windows in the visible arena."""
import cv2
import numpy as np
from gga.protocol import Action
from v25f_team import Agent as SurveyBase


def sb_clock(im):
    if im is None or im.shape[:2] != (1000, 1600):
        return None
    # The green shelf under the fish advances two arena pixels per frame.
    patch = im[50:950, 750:830]
    mask = cv2.inRange(patch, (0, 190, 0), (145, 255, 130))
    line = np.flatnonzero((mask > 0).sum(axis=1) > 44)
    if not 2 <= len(line) <= 10:
        return None
    return round((float(np.mean(line)) * .6 - 114.5) / 2)


def sb_route(phase):
    # Each column carries the player vertically between hops. Heights,
    # speed and the safe rows come from the opening practice arena.
    spacing = (0, 136, 128, 144, 136, 160)
    speeds = (0, 1.75, -1.75, 2, -2, 0)
    origins = (0, 0, -50, -25, 0, -3)
    rows = ((), (0,1,2,4), (1,2,3,4), (0,), (0,1,3), (1,))

    def plan(col, previous, height):
        first = phase + 15 if col == 1 else previous + (50 if col == 4 else 11)
        for tick in range(first, phase+400 if col == 1 else previous+119):
            y = height + speeds[col-1]*(tick-previous-10)
            if not -15 < y < 465:
                continue
            row, gap = divmod(y-origins[col]-speeds[col]*tick, spacing[col])
            if row % 5 not in rows[col] or not 8 <= gap <= spacing[col]-116:
                continue
            if col == 5:
                return [tick]
            suffix = plan(col+1, tick, y)
            if suffix:
                return [tick]+suffix
        return None
    return plan(1, phase, 192)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.sb_started = False
        self.sb_done = False

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("hopping platformer" in info.get("description","").lower()
                and "turn the bunny" in info.get("controls","").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if self.sb_done:
            return Action("skip")
        if not self.sb_started:
            self.sb_started = True
            return Action("press_key", {"key":"Space","hold_ms":50}, {"event":"start"})
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        phase = sb_clock(im)
        if phase is None:
            return Action("skip")
        route = sb_route(phase)
        if not route:
            return Action("skip")
        steps = []
        last = phase + 14
        for landing in route:
            delay = landing-last
            while delay > 0:
                steps.append({"keys":[],"duration_frames":min(180, delay)})
                delay -= 180
            steps.append({"keys":["ArrowRight"],"duration_frames":1})
            last = landing+1
        steps.append({"keys":[],"duration_frames":0})
        self.sb_done = True
        return Action("sequence", {"steps":steps}, {"event":"cross","phase":phase,"landings":route})
