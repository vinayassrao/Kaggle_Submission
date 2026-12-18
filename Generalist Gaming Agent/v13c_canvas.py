"""Keep gravity golf gestures inside the canvas and vary repeated rim shots."""
import cv2
import numpy as np
from v13b_gravity_recovery import Agent as RecoveryBase, golf_hold, golf_view


class Agent(RecoveryBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.last_roll = None
        self.repetitions = 0

    def step(self, obs, tools):
        action = super().step(obs, tools)
        meta = action.meta
        if meta.get("event") not in ("roll", "aim", "adjust") or "to" not in meta:
            return action
        if "planet" not in (obs.info or {}).get("description", "").lower():
            return action
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        scene = golf_view(im) if im is not None else None
        if scene is None:
            return action
        x, y, w, h = scene[-1]
        target = np.array(meta["to"], dtype=float)
        short = meta["event"] == "roll"
        if short:
            ball = np.array(meta["ball"])
            if self.last_roll is not None and np.linalg.norm(self.last_roll-ball) < 2:
                self.repetitions += 1
            else:
                self.repetitions = 0
            self.last_roll = ball
            if self.repetitions:
                target = ball+(target-ball)*(.60, .85, .45)[self.repetitions % 3]
        elif meta["event"] == "aim" and self.plan is not None:
            origin, goal, radius, pointer, tries = self.plan
            if meta["power"] < 190:
                target = origin+(pointer-origin)*260/meta["power"]
                self.plan = (origin, goal, radius, target, tries)
                meta["power"] = 260.
        clipped = np.clip(target, [x+3, y+3], [x+w-4, y+h-4])
        if not np.array_equal(clipped, target):
            meta["clipped"] = True
        return golf_hold(clipped, im.shape, meta, short=short)
