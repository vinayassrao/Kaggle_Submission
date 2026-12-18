"""Handle crowded planetary rims and preserve the intended direction near borders."""
import cv2
import numpy as np
from gga.protocol import Action
from v13c_canvas import Agent as CanvasBase, golf_hold, golf_view


class Agent(CanvasBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.picture = None
        self.frozen = 0
        self.nudges = 0

    def step(self, obs, tools):
        act = super().step(obs, tools)
        info = obs.info or {}
        description = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("planet" in description and "gravity" in description
                and all(k in controls for k in ("ball", "aim", "release", "mouse"))):
            return act
        self.frozen = self.frozen+1 if obs.image == self.picture else 0
        self.picture = obs.image
        meta = act.meta
        if self.frozen >= 10 and self.plan is None and act.tool == "skip":
            im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
            scene = golf_view(im) if im is not None else None
            if scene is not None and scene[3] is not None:
                # A resting ball can join two touching contours. Try a small
                # displacement toward the visible marker when tracking fails.
                self.nudges += 1
                self.frozen = 0
                self.golf_prev = None
                self.until_frame = obs.frame+12
                theta = self.nudges*2.4
                offset = 35*(self.nudges % 4)*np.array([np.cos(theta), np.sin(theta)])
                return golf_hold(scene[3]+offset, im.shape, {"event": "nudge"}, short=True)
        if meta.get("event") != "roll" or not meta.get("same"):
            return act
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        planets, _, _, marker, bounds = golf_view(im)
        if marker is None or not len(planets):
            return act
        ball = np.array(meta["ball"])
        planet = planets[np.argmin(abs(np.linalg.norm(planets[:, :2]-marker, axis=1)-planets[:, 2]))]
        if planet[2] >= 20 and not meta.get("clipped"):
            return act
        normal = ball-planet[:2]
        if np.linalg.norm(normal) < 1:
            return act
        normal /= np.linalg.norm(normal)
        tangent = np.array([-normal[1], normal[0]])
        delta = -220*normal+tangent*np.clip(meta["angle"]*320, -130, 130)
        x, y, w, h = bounds
        limit = np.where(delta > 0, [x+w-5, y+h-5], [x+5, y+5])
        scale = min(1., max(.1, planet[2]/30), *[float(a/b) for a, b in zip(limit-ball, delta) if abs(b) > 1])
        meta["scale"] = round(scale, 3)
        return golf_hold(ball+delta*scale, im.shape, meta, short=True)
