"""Find the Play panel, then excavate bot deposits beside the starting tunnel."""
import cv2
import numpy as np
from gga.protocol import Action
from v33_paddles import Agent as SurveyBase


def mine_frontier(im, recent):
    # The palette separates bot tiles, ordinary rock and hard build sites.
    patch = im[80:786, :805]
    green = cv2.inRange(patch, (70, 108, 65), (119, 162, 115))
    iron = cv2.inRange(patch, (150, 127, 127), (210, 187, 186))
    hard = cv2.inRange(patch, (102, 40, 51), (145, 75, 94))
    rock = cv2.inRange(patch, (120, 80, 68), (163, 119, 119))
    choices = []
    for kind, mask in enumerate((green, iron, hard, rock)):
        for row in range(-7, 6):
            for col in range(-6, 8):
                x = round(400 + col * 160 / 3)
                y = round(475 + row * 160 / 3)
                z = y - 80
                mass = cv2.countNonZero(mask[z-16:z+16, x-16:x+16])
                if mass < 470 or (x, y) in recent:
                    continue
                priority = 100 * (3-kind) - abs(row) - abs(3-col) * .4 + mass / 500
                choices.append((priority, x, y, kind))
    return max(choices, default=None)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.mine_due = 0
        self.mine_recent = []
        self.mine_start = False
        self.mine_epoch = None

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
        if self.mine_epoch is None:
            self.mine_epoch = obs.frame
        # Prioritize mobile bots before excavating a pair of build sites.
        # The main row is offset 53 pixels from each side passage.
        tick = (obs.frame - self.mine_epoch) // 20
        orders = {
            0: (560, 528), 3: (453, 528), 6: (613, 422), 9: (667, 422),
            12: (613, 368), 16: (720, 528), 19: (720, 422),
            23: (720, 422, "q"), 26: (560, 422), 30: (773, 422),
            34: (507, 528), 39: (507, 581), 43: (560, 581),
            47: (560, 368), 51: (613, 315), 56: (773, 368),
            60: (453, 581), 64: (400, 475), 68: (507, 422),
            73: (613, 528), 78: (613, 581), 84: (667, 528),
            90: (400, 475), 96: (347, 475), 102: (560, 368),
            108: (613, 315), 114: (773, 368), 120: (667, 581),
            126: (453, 581), 132: (400, 581), 138: (507, 528, "w"),
            142: (507, 528, "m"), 146: (560, 635), 151: (773, 528),
            156: (667, 581), 161: (613, 581), 166: (400, 581),
            172: (560, 635, "w"), 177: (560, 635, "m"),
            182: (400, 581, "w"), 187: (400, 581, "m"),
            193: (507, 528, "w"), 198: (507, 528, "m"),
        }
        if tick in orders:
            x, y, *key = orders[tick]
            if not key:
                return Action("click", {"x": x, "y": y}, {"event": "excavate"})
            if key[0] == "m":
                return Action("move", {"x": x, "y": y}, {"event": "survey"})
            return Action("sequence", {"steps": [
                {"x": x, "y": y, "duration_frames": 4},
                {"keys": key, "duration_frames": 2},
                {"keys": [], "duration_frames": 0}
            ]}, {"event": "construct", "key": key[0]})
        if tick < 200:
            return Action("skip")
        # Fall back behind the defenses, away from the eastern entrance.
        if tick >= 260:
            if tick < 265:
                self.mine_due = obs.frame + 240
                return Action("click", {"x": 451, "y": 476, "button": "right"}, {"event": "retreat"})
            return Action("skip")
        pick = mine_frontier(im, self.mine_recent)
        if pick:
            _, x, y, kind = pick
            self.mine_recent = (self.mine_recent + [(x, y)])[-6:]
            self.mine_due = obs.frame + 100
            return Action("click", {"x": x, "y": y}, {"event": ["bot", "iron", "hard", "rock"][kind]})
        self.mine_recent = []
        return Action("move", {"x": 1250, "y": 640}, {"event": "inspect"})
