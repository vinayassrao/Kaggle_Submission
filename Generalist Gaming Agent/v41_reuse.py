"""Aim with v37d and reuse queued input when it already covers the next turn."""
import math

import cv2
import numpy as np
from gga.protocol import Action
from v40_cockpit import Agent as CockpitBase


def fig_targets(image):
    # The infection gauge sits outside the search area. Ignore the tail
    # lights and the small red trunks below the horizon.
    b, g, r = cv2.split(image[30:193, :740])
    red = (g < 45) & (b < 45) & (r > 32) & (cv2.subtract(r, g) > 28) & (cv2.subtract(r, b) > 24)
    red[:36, 610:] = False
    blobs = cv2.connectedComponentsWithStats(red.astype(np.uint8))[2]
    targets = []
    for left, top, width, height, area in blobs[1:]:
        u, v = float(2*left + width), float(60 + 2*top + height)
        if area < 14 or height < 3 or (v > 235 and area < 90):
            continue
        # Invert the settled 20 degree camera pitch at invader altitude.
        a = min(.327, (500-v)/1000)
        z = (1431.6*a - 187.94) / (.342 - .9397*a)
        x = (u-800) / 1000 * (1431.6 + .9397*z)
        if 180 < z < 11500:
            targets.append((x, z))
    return targets


def fig_rotate(x, z, turn):
    angle = math.radians(turn*6)
    c, s = math.cos(angle), math.sin(angle)
    return x*c-z*s, x*s+z*c


def fig_command(obs, turn, meta):
    """Reuse a complete key state only while the queued program covers the next grid."""
    grid = obs.info.get("grid_frames", 4)
    direction = "ArrowRight" if turn > 0 else "ArrowLeft"
    keys = ["Space", direction] if turn else ["Space"]
    # A command returned for frame f takes effect at f+grid. The half-open
    # interval through f+2*grid covers all four frames this command controls.
    if grid == 4 and obs.frame is not None and abs(turn) in (0, 4):
        start = obs.frame + grid
        for step in obs.program:
            if (step["start_frame"] <= start and step["end_frame"] >= start + grid
                    and set(step["keys"]) == set(keys) and not step["buttons"]
                    and step.get("x") is None and step.get("y") is None):
                return Action("skip", {}, meta)
    moves = []
    if turn:
        # Extend a full turn by one grid only. A change of aim overrides it
        # at the next grid. If a reply is late, the queued tail releases yaw.
        duration = 8 if grid == 4 and abs(turn) == 4 else abs(turn)
        moves.append({"keys": keys, "duration_frames": duration})
    moves.append({"keys": ["Space"], "duration_frames": 4-abs(turn)})
    return Action("sequence", {"steps": moves}, meta)


class Agent(CockpitBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.fig_old = []
        self.fig_turn = self.fig_pending = 0
        self.fig_due = 1.1
        self.fig_won = self.fig_played = False

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("planet figadore" in info.get("description", "").lower()
                and "fires missiles" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed or not hasattr(self, "fig_old"):
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if self.fig_won:
            return Action('skip')
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if im is None or im.shape[:2] != (500, 800):
            return Action("skip")
        # Only a live game has a solid red/green column on the right.
        gauge = im[96:267, 762:769]
        if np.mean(gauge[:, :, 1:].max(axis=2) > 100) < .8:
            # Two gold lines in the center distinguish success from the
            # red failure text and the high title lettering.
            blue, green, red = cv2.split(im)
            gold = (red > 155) & (green > 130) & (blue < 110)
            if (self.fig_played and gold[60:150].sum() < 100
                    and gold[171:238].sum() > 1200 and gold[294:327].sum() > 500):
                self.fig_won = True
                return Action("skip", {}, {"event": "saved"})
            self.fig_old = []
            self.fig_turn = self.fig_pending = 0
            if obs.elapsed_s < self.fig_due:
                return Action("skip")
            self.fig_due = obs.elapsed_s + 1.4
            return Action("press_key", {"key": "Space", "hold_ms": 100},
                          {"event": "launch"})

        self.fig_played = True
        targets = fig_targets(im)
        old = [fig_rotate(x, z, self.fig_turn) for x, z in self.fig_old]
        self.fig_old = targets
        turn = 4
        if targets:
            x, z = min(targets, key=lambda p: p[1] + 1.3*abs(p[0]))
            # Remove camera rotation before estimating lateral motion.
            drift = 0
            if old:
                px, pz = min(old, key=lambda p: math.hypot(x-p[0], z-p[1]+180))
                if abs(pz-z-180) < max(700, z*.3):
                    drift = max(-75, min(75, (x-px)/4))
            x += drift * (4 + z/300)
            x, z = fig_rotate(x, z, self.fig_pending)
            turn = max(-4, min(4, round(math.degrees(math.atan2(x, z-180))/6)))
        self.fig_turn, self.fig_pending = self.fig_pending, turn
        return fig_command(obs, turn, {"event": "aim" if targets else "scan",
                                       "turn": turn, "seen": len(targets)})
