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


def rainbow_level(image, button):
    # Each completed upgrade fills one 20 px pennant, spaced 24 px apart.
    y,x,_ = button
    # A maxed row hides its cost and moves the button up. Look for a
    # horizontal run of filled pennants over the full range of offsets.
    samples = image[y+14:y+48, x-710:x-470:24]
    # Every row has its own colour. Unlit flags are nearly beige.
    lit = np.ptp(samples, axis=2)>65
    return int(lit.sum(axis=1).max(initial=0))


def rainbow_target(image, buttons):
    if len(buttons) == 1 and buttons[0][0] > .85*image.shape[0]:
        return 0
    if len(buttons) != 4 or buttons[0][1] < 710:
        return None
    levels = [rainbow_level(image, b) for b in buttons[:3]]
    # Order estimated by minimizing waiting time to max out both income
    # upgrades under an idealized steady stream of whole gold pickups.
    # S raises the value of each coin and M increases the arrival rate.
    planned = [0,0]
    for upgrade in "SMMSMSMMSSMMSMSMSMSS":
        row = int(upgrade == "S")
        planned[row] += 1
        if levels[row] < planned[row]:
            return row
    if levels[2] < 10:
        return 2
    return None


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
        wanted = rainbow_target(image,buttons)
        for i,(y,x,enabled) in enumerate(buttons):
            if enabled and i == wanted:
                return Action("click",{"x":x,"y":y},
                              {"event":"buy","row":i,"rows":len(buttons)})
        return Action("skip",{},{"event":"saving","rows":len(buttons)})
