"""Change the tangential impulse when repeated rim shots fail."""
import cv2
import numpy as np
from v13d_rim import Agent as RimBase, golf_view, golf_hold


class Agent(RimBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.rim_marker = None
        self.shots = 0

    def step(self, obs, tools):
        act = super().step(obs, tools)
        meta = act.meta
        if meta.get("event") != "roll" or not meta.get("same"):
            return act
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        planets, _, _, marker, bounds = golf_view(im)
        if marker is None or not len(planets):
            return act
        if self.rim_marker is None or np.linalg.norm(self.rim_marker-marker) > 6:
            self.rim_marker, self.shots = marker, 0
        self.shots += 1
        if self.shots <= 8:
            return act
        planet = planets[np.argmin(abs(np.linalg.norm(planets[:, :2]-marker, axis=1)-planets[:, 2]))]
        ball = np.array(meta["ball"])
        normal = ball-planet[:2]
        if np.linalg.norm(normal) < 1:
            return act
        normal /= np.linalg.norm(normal)
        tangent = np.array([-normal[1], normal[0]])*np.sign(meta["angle"])
        # Try different slopes in groups so a useful push can be repeated.
        inward, lateral = [(65, 120), (105, 160), (32, 90), (100, -110),
                           (170, 165), (60, 145)][((self.shots-9)//4) % 6]
        if abs(meta["angle"]) < .25:
            lateral = 65
        target = ball-normal*inward+tangent*lateral
        x, y, w, h = bounds
        target = np.clip(target, [x+3, y+3], [x+w-4, y+h-4])
        meta.pop("scale", None)
        meta.pop("clipped", None)
        meta.update(rim_attempt=self.shots, inward=inward, lateral=lateral)
        return golf_hold(target, im.shape, meta, short=True)
