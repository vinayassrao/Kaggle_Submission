"""Transfer line steering to a centred 512px board on a larger display."""
import cv2
import numpy as np
from gga.protocol import Action
from v14b_speed import line_scene, line_plan
from v15e_cross import Agent as BounceBase


class Agent(BounceBase):
    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("green line" in desc and "orange" in desc and "blue" in desc
                and "arrow" in controls and "space" in controls
                and info.get("width", 0) > 640):
            return super().step(obs, tools)
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2]) < 640:
            return super().step(obs, tools)
        # The coloured board has the same pixel pitch as the host version.
        # Keep a 64px white margin on all four sides for the shared detector.
        y, x = im.shape[0]//2-320, im.shape[1]//2-320
        im = im[y:y+640, x:x+640]
        if im[::16, :48, :].mean() < 235 or im[80:560:16, 80:560:16, 0].mean() > 220:
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        scene = line_scene(im, self.line_x)
        if scene is None:
            self.line_x = 320
            self.pending_dx = 0
            self.line_speed = 12.
            self.previous_blocks = []
            return Action("press_key", {"key": "Space", "hold_ms": 100}, {"event": "start"})
        x, centre, damage, blocks, heals = scene
        rates = [(y-v)/4 for x1, y, w, h in blocks for u, v, a, b in self.previous_blocks
                 if abs(x1-u) <= 1 and abs(w-a)+abs(h-b) <= 3
                 and 40 <= y-v <= 160 and y < 500]
        if rates:
            # A level change can add 3 px/frame all at once. Match the
            # observed displacement instead of rejecting sudden changes.
            self.line_speed = round(float(np.median(rates)))
        self.previous_blocks = blocks
        if (obs.last_action or {}).get("dropped"):
            self.pending_dx = 0
        self.line_x = min(560, max(80, x+self.pending_dx))
        path = line_plan(self.line_x, centre, damage, blocks, heals, self.line_speed)
        self.pending_dx = sum(path)*12
        steps = []
        for direction in path:
            keys = [] if not direction else ["ArrowRight" if direction > 0 else "ArrowLeft"]
            if steps and steps[-1]["keys"] == keys:
                steps[-1]["duration_frames"] += 1
            else:
                steps.append({"keys": keys, "duration_frames": 1})
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps},
                      {"event": "track", "x": x, "centre": centre, "damage": round(damage, 2),
                       "speed": round(self.line_speed, 2), "dx": self.pending_dx})
