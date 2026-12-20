"""Purchase visible upgrades while the unicorn collects gold."""
import cv2
import numpy as np
from gga.protocol import Action
from v23_orbits import Agent as SurveyBase


def rainbow_buttons(image):
    """Locate solid pink actions and their disabled tan counterparts."""
    if image is None:
        return []
    h,w = image.shape[:2]
    region = image[::2,::2]
    pink = cv2.inRange(region,(101,73,186),(150,117,251))
    tan = cv2.inRange(region,(164,187,199),(180,203,215))
    result = []
    for enabled,mask in ((True,pink),(False,tan)):
        for x,y,width,height,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if 50 <= width <= 72 and 16 <= height <= 25 and area > .58*width*height:
                cx,cy = int(x*2+width),int(y*2+height)
                if .46*w < cx < .85*w:
                    result.append((cy,cx,enabled))
    return sorted(result)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.rainbow_due = 0

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description","").lower()
        if not ("unicorn" in desc and "rainbow" in desc and
                "upgrade" in info.get("controls","").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.rainbow_due:
            return Action("skip")
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        buttons = rainbow_buttons(image)
        self.rainbow_due = obs.frame + 10
        for i,(y,x,enabled) in enumerate(buttons):
            if enabled:
                return Action("click",{"x":x,"y":y},
                              {"event":"buy","row":i,"rows":len(buttons)})
        return Action("skip",{},{"event":"saving","rows":len(buttons)})
