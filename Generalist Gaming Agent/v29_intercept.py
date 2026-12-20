"""Screen-based melee interception for a last-hit defense game."""
import cv2
import numpy as np
from gga.protocol import Action
from v28b_water import Agent as SurveyBase


def ptb_bar(im):
    """The dark green health bar stays above the horned attacker."""
    green = cv2.inRange(im[:530, 270:370], (0, 65, 0), (95, 171, 68))
    bars = []
    for contour in cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if 2 <= h <= 5 and 4 <= w <= 33 and y >= 40:
            bars.append((w, 4 * round((y - 41) / 4)))
    return max(bars, default=(0, None))


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.ptb_x, self.ptb_y = 420, 400
        self.ptb_mode = "approach"
        self.ptb_hits = 0

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("last hit" in info.get("description", "").lower()
                and "creep" in info.get("description", "").lower()
                and "backtrack" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000, 1600):
            return Action("skip")
        width, enemy = ptb_bar(im)
        x, y = self.ptb_x, self.ptb_y
        steps = []
        # Two 100 ms taps fit a decision. The next keydown takes effect
        # four frames after this observation. Each arrow tap moves four px.
        for tick in range(2):
            keys = []
            mode = self.ptb_mode
            if mode == "approach" and x <= 312:
                self.ptb_mode = mode = "rescue"
                keys.append("Backspace")
            if mode == "climb":
                if y <= 76:
                    self.ptb_mode = mode = "guard"
                elif (enemy is not None and width >= 26 and
                      32 <= y - enemy - 8 - 4 * tick <= 76):
                    self.ptb_mode = mode = "duel"
            if mode == "approach":
                # Reach the wall just in time to push the attacker back.
                tx, ty = 312, 508
            elif mode == "climb":
                # Stay one step outside melee range to avoid a sidestep.
                tx, ty = 316, 76
            elif mode == "guard":
                # New waves start inside the upper end of the attack band.
                tx, ty = 312, 76
                keys.append("Space")
            else:
                tx, ty = 312, y
                keys.append("Space")
                if mode == "duel" and 4 <= self.ptb_hits < 9:
                    ty += 4
                self.ptb_hits += 1
                if self.ptb_hits >= (9 if mode == "rescue" else 12):
                    self.ptb_hits = 0
                    self.ptb_mode = "climb"
            if x != tx:
                keys.append("ArrowLeft" if x > tx else "ArrowRight")
                x += -4 if x > tx else 4
            if y != ty:
                keys.append("ArrowUp" if y > ty else "ArrowDown")
                y += -4 if y > ty else 4
            steps.extend([{"keys": keys, "duration_frames": 1},
                          {"keys": [], "duration_frames": 1}])
        self.ptb_x, self.ptb_y = x, y
        return Action("sequence", {"steps": steps},
                      {"event": mode, "x": x, "y": y, "enemy": enemy, "bar": width})
