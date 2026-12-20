"""Patrol the lower dungeon rows using the two visible movement arrows."""
import cv2
import numpy as np
from gga.protocol import Action
from v31b_vault import Agent as SurveyBase


def rr_arrows(im):
    if im is None or im.shape[:2] != (1000, 1600):
        return False
    # Opposite double chevrons. The two upper tips of the down button
    # should match the lower tips of the up button after reflection.
    for x, flip in ((684, False), (761, True)):
        patch = cv2.cvtColor(im[316:345, x-14:x+15], cv2.COLOR_BGR2GRAY)
        if flip:
            patch = patch[::-1]
        ink = patch < 100
        if not (ink[6:10, 12:17].mean() > .6 and
                ink[6:10, 5:9].mean() < .2 and
                ink[19:23, 6:10].mean() > .5 and
                ink[20:24, 12:17].mean() < .3):
            return False
    return True


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.rr_due = 0

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("rpg that runs backwards" in info.get("description", "").lower()
                and "forward, backward" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.rr_due:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if not rr_arrows(im):
            return Action("skip", {}, {"event": "check_arrows"})
        # Move from row 1 to row 3 once. Each cycle walks to row 6 and
        # returns without hitting a wall or triggering the bat dialogue.
        route = ([] if self.rr_due else [761, 761]) + ([761] * 3 + [684] * 3) * 10
        steps = []
        for x in route:
            steps.append({"x": x, "y": 330, "buttons": ["left"], "duration_frames": 1})
            steps.append({"buttons": [], "duration_frames": 1})
        self.rr_due = obs.frame + len(steps)
        return Action("sequence", {"steps": steps}, {"event": "patrol", "taps": len(route)})
