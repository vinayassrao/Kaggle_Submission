"""Find the Play panel, then excavate bot deposits beside the starting tunnel."""
import cv2
import numpy as np
from gga.protocol import Action
from v33_paddles import Agent as SurveyBase


def mine_frontier(im, recent):
    # The palette separates bot tiles, ordinary rock and hard build sites.
    patch = im[80:786, :805]
    green = cv2.inRange(patch, (70, 108, 65), (119, 162, 115))
    rock = cv2.inRange(patch, (120, 80, 68), (163, 119, 119))
    choices = []
    for kind, mask in enumerate((green, rock)):
        for row in range(-7, 6):
            for col in range(-6, 8):
                x = round(400 + col * 160 / 3)
                y = round(475 + row * 160 / 3)
                z = y - 80
                mass = cv2.countNonZero(mask[z-16:z+16, x-16:x+16])
                if mass < 470 or (x, y) in recent:
                    continue
                priority = 100 * (1-kind) - abs(row) - abs(3-col) * .4 + mass / 500
                choices.append((priority, x, y, kind))
    return max(choices, default=None)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.mine_due = 0
        self.mine_recent = []
        self.mine_start = False

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("core's tunnel" in info.get("description", "").lower()
                and "dig it" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.mine_due:
            return Action("skip")
        self.mine_due = obs.frame + 20
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (900, 1600):
            return Action("skip")
        if not self.mine_start:
            title = cv2.inRange(im[310:366, 740:860], (145, 120, 0), (255, 255, 188))
            if cv2.countNonZero(title) > 180:
                self.mine_start = True
                return Action("click", {"x": 800, "y": 335}, {"event": "play"})
            return Action("skip")
        energy = cv2.inRange(im[820:890, :190], (125, 110, 0), (255, 255, 180))
        if cv2.countNonZero(energy) < 300:
            return Action("skip")
        pick = mine_frontier(im, self.mine_recent)
        if pick:
            _, x, y, kind = pick
            self.mine_recent = (self.mine_recent + [(x, y)])[-6:]
            self.mine_due = obs.frame + 64
            return Action("click", {"x": x, "y": y}, {"event": "bot" if kind == 0 else "rock"})
        self.mine_recent = []
        return Action("move", {"x": 1250, "y": 640}, {"event": "inspect"})
