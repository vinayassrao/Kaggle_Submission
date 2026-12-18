"""V6 with native-resolution targeting and frame-timed pointer gestures."""
import re

import cv2
import numpy as np
from gga.protocol import Action
from v6_control_semantics import Agent as ExplorerBase


def components(mask):
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
    return [tuple(map(int, row)) for row in stats[1:] if row[4] >= 6]


def landing(green, markers):
    """Find a marked landing surface and the facing edge of a second surface."""
    h, w = green.shape
    for x, y, dx, dy, area in markers:
        if not (3 <= dx <= .025*w and 3 <= dy <= .035*h and .2*h < y < .85*h):
            continue
        top = y + dy
        cx = x + dx//2
        # Require solid supports on two scanlines below the horizontal edge.
        row = (green[top+h//40] < 184) & (green[top+h//10] < 184)
        runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        spans = [(int(l), int(r)) for l, r in runs if r-l >= 4]
        for i, (l, r) in enumerate(spans):
            if not l <= cx < r or abs(cx-(l+r)/2) > max(4, .15*(r-l)):
                continue
            if len(spans) != 2:
                continue
            edge = spans[1-i][0 if i == 0 else 1]
            return edge, top, cx, r-l


def shot(green, markers):
    """Match a small isolated ball and a colored rim on a larger circle."""
    h, w = green.shape
    circles = [(x, y, a, b) for x, y, a, b, n in components(green > 105)
               if .1*h < y < .9*h and abs(a-b) <= max(2, .08*a) and n >= a*1.7]
    balls = [(x+a//2, y+b//2) for x, y, a, b in circles if .007*h <= a <= .017*h]
    if len(balls) != 1:
        return
    for x, y, a, b in circles:
        if a < .035*h:
            continue
        for l, t, dx, dy, _ in markers:
            u, v = l+dx//2, t+dy//2
            if abs(np.hypot(u-x-a/2, v-y-b/2)-a/2) < 4:
                return (*balls[0], u, v)


class Agent(ExplorerBase):
    def reset_game(self, info):
        super().reset_game(info)
        brief = (info or {}).get("controls", "").lower()
        self.mode = None
        if all(k in brief for k in ("hold", "mouse", "release")):
            if re.search(r"\b(grow|extend|stretch)\b", brief):
                self.mode = "grow"
            elif "aim" in brief and "ball" in brief:
                self.mode = "aim"
        self.previous = self.pending = self.rate = None
        self.until = self.misses = self.retries = 0

    def _measure(self, obs, green):
        p = self.pending
        last = obs.last_action or {}
        if p["start"] is None:
            if not last.get("ok") or last.get("tool") != "sequence" or last.get("frame") is None:
                self.pending = None
                self.until = obs.frame+4
                return {"event": "unconfirmed"}
            p["start"] = last["frame"]
        age = obs.frame-p["start"]
        if age > p["duration"]:
            self.pending = None
            self.until = obs.frame + (12 if self.mode == "grow" else 4)
            return {"event": "settle"}
        if age >= 3 and self.mode == "grow":
            x, y = p["edge"], p["top"]
            column = (green[:y, max(0, x-4):x+4] < 180).sum(axis=1) >= 2
            length = int(np.argmax(np.r_[~column[::-1], True]))
            speed = length/age
            if .3*self.rate < speed < 2.5*self.rate:
                self.rate = .35*self.rate + .65*speed
                return {"event": "measure", "length": length, "age": age,
                        "rate": round(self.rate, 3)}
        return {"event": "holding", "age": age}

    def _gesture(self, x, y, frames, meta):
        frames = int(np.clip(round(frames), 1, 60))
        self.pending = dict(start=None, duration=frames, edge=x, top=y)
        self.previous = None
        return Action("sequence", {"steps": [
            {"buttons": ["left"], "x": x, "y": y, "duration_frames": frames},
            {"buttons": [], "keys": [], "duration_frames": 0}]},
            {"event": "timed", "mode": self.mode, "hold": frames, **meta})

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not obs.last_action):
            brief = (obs.info or {}).get("controls", "").lower()
            if not (all(k in brief for k in ("hold", "mouse", "release"))
                    and (re.search(r"\b(grow|extend|stretch)\b", brief)
                         or ("aim" in brief and "ball" in brief))):
                return super().step(obs, tools)
            self.reset_game(obs.info)
        if getattr(self, "mode", None) is None or obs.frame is None:
            return super().step(obs, tools)
        last = obs.last_action or {}
        if last.get("dropped") or last.get("notice") or last.get("ok") is False:
            self.pending = self.previous = None
            self.until = obs.frame+4
            return Action("wait", {"duration_ms": 50, "release_inputs": True})
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.until:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return Action("skip")
        green = im[:, :, 1]
        if self.pending is not None:
            return Action("skip", {}, self._measure(obs, green))
        markers = components(cv2.subtract(im[:, :, 2], green) > (85 if self.mode == "grow" else 32))
        if self.mode == "grow":
            found = landing(green, markers)
            if found:
                edge, top, cx, width = found
                # A bordered button immediately above the play surface blocks a new hold.
                zone = green[max(0, top-green.shape[0]//9):top-8]
                for x, y, a, b, n in components(zone < 207):
                    if 1.45*b < a < 4*b and b > .025*len(green) and n > .55*a*b:
                        self.previous = None
                        self.until = obs.frame + 20
                        return Action("click", {"x": x+a//2, "y": top-8-len(zone)+y+b//2},
                                      {"event": "restart"})
                if found == self.previous:
                    self.misses = 0
                    self.rate = self.rate or len(green)*.02
                    return self._gesture(edge, top, abs(cx-edge)/self.rate,
                                         dict(target=cx, width=width, rate=round(self.rate, 3)))
        else:
            found = shot(green, markers)
            if found:
                x, y, u, v = found
                if getattr(self, "aim_target", None) != (u, v):
                    self.aim_target = (u, v)
                    self.retries = 0
                if found == self.previous:
                    distance = float(np.hypot(x-u, y-v))
                    duration = distance/len(green)*28 * (1+.15*(self.retries % 4))
                    self.retries += 1
                    return self._gesture(u, v, duration, dict(ball=[x, y], target=[u, v]))
                self.misses = 0
        self.previous = found
        self.misses += 1
        if self.misses <= 6:
            return Action("skip", {}, {"event": "observe", "target": found})
        return super().step(obs, tools)
