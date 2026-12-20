"""Take cover on the submerged slope while the timed waves advance."""
import cv2
import numpy as np
from gga.protocol import Action
from v29_intercept import Agent as SurveyBase


def sea_start(im):
    """Find the light Start button in the dark loading panel."""
    if im is None or im.shape[:2] != (1000, 1600):
        return None
    panel = im[452:514, 710:890]
    light = cv2.inRange(panel, (190, 190, 190), (255, 255, 255))
    for c in cv2.findContours(light, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 90 <= w <= 110 and 16 <= h <= 24 and cv2.contourArea(c) > 1350:
            return 710 + x + w // 2, 452 + y + h // 2
    return None


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.sea_click = None
        self.sea_settled = False

    def step(self, obs, tools):
        info = obs.info or {}
        brief = info.get("description", "").lower()
        if not ("waves of alien" in brief and "water" in brief
                and "start button" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if self.sea_settled:
            return Action("skip")
        if self.sea_click is not None and obs.elapsed_s - self.sea_click < .8:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        button = sea_start(im)
        if button:
            self.sea_click = obs.elapsed_s
            return Action("click", {"x": button[0], "y": button[1]}, {"event": "start"})
        if self.sea_click is None or im is None:
            return Action("skip")
        # The mountain rises to the right. Move left into deep cover.
        # Releasing the controls lets the diver settle on the slope.
        self.sea_settled = True
        return Action("sequence", {"steps": [
            {"keys": ["ArrowLeft"], "duration_frames": 80},
            {"keys": [], "duration_frames": 0}
        ]}, {"event": "shelter"})
