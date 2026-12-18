"""V10b plus a drag controller for games where the player shapes a road."""
import re

import cv2
import numpy as np
from gga.protocol import Action
from v10b_timed_pointer import Agent as ExplorerBase


def corridor(red, current):
    """Find clear vertical intervals in the vehicle's path, in image fractions."""
    h, w = red.shape
    path = red[:, int(w*.19):]
    occupied = cv2.dilate(path.astype(np.uint8), np.ones((4, 3), np.uint8))
    rows = occupied.sum(axis=1) >= max(4, w*.015)
    spans = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    lower = .05
    choices = []
    for start, end in spans:
        if end-start < h*.045:
            continue
        choices.append((lower, float(start/h)))
        lower = float(end/h)
    if not choices:
        return current
    choices.append((lower, .95))
    # The wheels ride on the pointer line. Leave space above for the body.
    safe = [(a+.115, b-.025) for a, b in choices if b-a > .15]
    if not safe:
        return current
    if any(a <= current <= b for a, b in safe):
        return current
    a, b = min(safe, key=lambda p: abs(sum(p)/2-current)-.3*(p[1]-p[0]))
    return float(np.clip((a+b)/2, .155, .84))


class Agent(ExplorerBase):
    def step(self, obs, tools):
        controls = (obs.info or {}).get("controls", "").lower()
        if not ("drag" in controls and re.search(r"(shape|draw|raise|lower).*?(road|terrain|track)", controls)):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(obs.info)
            self.height = .5
            self.last_press = -10
            self.last_drag = -10
            self.active = False
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if im is None:
            return Action("wait", {"duration_ms": 50, "release_inputs": True})
        h, w = im.shape[:2]
        width = obs.info.get("width", 4*w)
        height = obs.info.get("height", 4*h)
        blue, green, red = cv2.split(im)
        yellow = (red > 185) & (green > 185) & (blue < 155)
        for x, y, dx, dy, area in cv2.connectedComponentsWithStats(yellow.astype(np.uint8))[2][1:]:
            if dx > .14*w and dy > .07*h and y > .4*h and area > .55*dx*dy:
                if obs.elapsed_s-self.last_press < .8:
                    return Action("skip")
                self.last_elapsed = obs.elapsed_s
                self.last_press = obs.elapsed_s
                self.height, self.active, self.last_drag = .5, True, -10
                return Action("click", {"x": int((x+dx/2)*width/w), "y": int((y+dy/2)*height/h)},
                              {"event": "start"})
        if not self.active:
            return super().step(obs, tools)
        self.last_elapsed = obs.elapsed_s
        hazard = (red > 145) & (blue < 80) & (green < 80)
        target = corridor(hazard, self.height)
        last = obs.last_action or {}
        if (target == self.height and obs.elapsed_s-self.last_drag < 6
                and not last.get("dropped") and last.get("ok") is not False):
            return Action("skip")
        self.height, self.last_drag = target, obs.elapsed_s
        return Action("sequence", {"steps": [
            {"buttons": ["left"], "x": width//2, "y": int(height*target), "duration_frames": 0}]},
            {"event": "steer", "height": round(target, 4)})
