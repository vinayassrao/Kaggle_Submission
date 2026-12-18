"""Set up long crossings by catching the edge of the departure platform."""
import cv2
import numpy as np
from gga.protocol import Action
from v14b_speed import Agent as LineBase


def fall_bars(im):
    b, g, r = cv2.split(im[1:921:2, 480:1120:2])
    mask = ((r > 190) & (g < 36) & (b < 65)) | ((r < 201) & (g > 175) & (b < 70))
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
    return sorted((int(y*2), int(480+2*x+w), bool(g[y+h//2, x+w//2] > 150))
                  for x, y, w, h, area in stats[1:] if w >= 29 and h >= 2)


class Agent(LineBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.cross_until = 0
        self.fall_attempt = 0
        self.fall_start = True
        self.fall_launch = True
        self.fall_prev = []

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("upside down" in info.get("description", "").lower()
                and "hero" in info.get("controls", "").lower()
                and "platform" in info.get("description", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000, 1600):
            return Action("skip")
        if im[100:800:10, 540:1050:10].mean() < 30:
            if not self.fall_launch:
                self.fall_attempt += 1
            self.cross_until = 0
            self.fall_start = True
            self.fall_launch = True
            self.fall_prev = []
            return Action("click", {"x": 800, "y": 500}, {"event": "restart"})
        bars = fall_bars(im)
        if not bars:
            return Action("skip")
        scroll = [v-y for y,x,_ in bars for v,u,_ in self.fall_prev if abs(x-u)<4 and 0<=v-y<200]
        dy = int(np.median(scroll)) if scroll else 0
        self.fall_prev = bars
        if dy > 2:
            self.fall_start = False
        limit = 325 if self.fall_start else 470
        row, centre, boost = max((p for p in bars if p[0] < limit), default=bars[0])
        target = centre-16
        # On long transfers use the side facing the next two platforms.
        # Begin crossing as the scroll settles, allowing for input delay.
        ahead = [x for y, x, _ in bars if y > row+100][:2]
        edge = 0
        if not self.fall_start and row >= 380 and len(ahead) == 2:
            if min(ahead) > centre+190:
                edge = 1
            elif max(ahead) < centre-190:
                edge = -1
        if edge and self.fall_attempt % 2 == 0:
            target += 40*edge
            if 415 <= row <= 445 and dy <= 2:
                self.cross_until = obs.frame+28
                self.cross_target = ahead[1]-16
        if obs.frame < self.cross_until:
            target = self.cross_target
        target = max(481, min(1118, target))
        if self.fall_launch:
            self.fall_launch = False
            return Action("click", {"x": target, "y": 500}, {"event": "launch"})
        # Steering is per mouse event. Vary y to issue one event each frame.
        steps = [{"x": target, "y": 450+i*10, "duration_frames": 1} for i in range(4)]
        steps.append({"duration_frames": 0})
        return Action("sequence", {"steps": steps},
                      {"event": "steer", "x": centre, "y": row, "dy": dy, "boost": boost, "attempt": self.fall_attempt, "edge": edge, "target": target})
