"""Fly a level bombing run using the plane and building colors on screen."""
import math

import cv2
import numpy as np
from gga.protocol import Action
from v38_probe import Agent as SurveyBase


def sop_objects(image, last_y):
    """Locate the centered cyan plane and magenta targets in a 400x250 view."""
    b, g, r = [x.astype(np.int16) for x in cv2.split(image[:219])]
    cyan = ((g > 70) & (b > 65) & (g > 1.22*r+8) & (b > 1.18*r+8))
    # The camera tracks the plane horizontally. The map is below this crop.
    sy, sx = np.nonzero(cyan[6:, 238:263])
    sy = sy + 6
    if len(sy) < 8:
        return None, []
    histogram = np.bincount(sy, minlength=219)
    density = np.convolve(histogram, np.ones(13), mode="same")
    y = int(np.argmax(density - .09*np.abs(np.arange(219)-last_y)))
    use = np.abs(sy-y) <= 10
    if use.sum() < 8:
        return None, []
    y = float(np.mean(sy[use]))
    # Fit the long axis of the fuselage; wings and wheels add a little noise.
    points = np.column_stack((sx[use], sy[use]))
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    slope = math.degrees(math.atan2(axis[1], axis[0]))
    slope = (slope+90) % 180 - 90
    purple = (r > 82) & (b > 65) & (r > 1.42*g+12) & (b > 1.28*g+7)
    purple[:26] = False
    purple[:, 238:263] = False
    joined = cv2.dilate(purple.astype(np.uint8), np.ones((3, 3), np.uint8))
    boxes = cv2.connectedComponentsWithStats(joined)[2][1:]
    targets = [(x+w*.5, y0+h*.5) for x,y0,w,h,area in boxes
               if 8 <= w <= 40 and 4 <= h <= 35 and area >= 36]
    return (y, slope), targets


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.sop_leg = 1
        self.sop_start = 0.
        self.sop_reverse = 0
        self.sop_y = 169.
        self.sop_pending = 0
        self.sop_menu = False

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("biplane" in info.get("description", "").lower()
                and "refuel" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        now = obs.elapsed_s
        if now <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = now
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            return Action("skip")
        h, w = image.shape[:2]
        if (h,w) != (250,400):
            image = cv2.resize(image, (400,250))
        # Read the green CADET lettering in the first menu card.
        tag = image[104:114, 65:94].astype(np.int16)
        if ((tag[:,:,1] > tag[:,:,2]+35) & (tag[:,:,1] > tag[:,:,0]+25)).sum() >= 4:
            if self.sop_menu and now-self.sop_start < 1.5:
                return Action("skip")
            self.sop_menu = True
            self.sop_start = now
            self.sop_leg = 1
            self.sop_reverse = self.sop_pending = 0
            self.sop_y = 169.
            return Action("click", {"x": int(w*4*.17), "y": int(h*4*.49)}, {"event": "cadet"})
        if self.sop_menu:
            self.sop_menu = False
            return Action("click", {"x": int(w*2), "y": int(h*2)}, {"event":"focus"})
        pose, targets = sop_objects(image, self.sop_y)
        if pose is None:
            return Action("skip")
        y, slope = pose
        # Respawn returns the plane to the strip after a crash.
        if abs(y-169) < 5 and abs(self.sop_y-y) > 27:
            self.sop_leg = 1
            self.sop_start = now
            self.sop_pending = self.sop_reverse = 0
        self.sop_y = y
        if now - self.sop_start > 18.5 and not self.sop_reverse:
            self.sop_reverse = 18
            self.sop_start = now
        keys = ["z"]
        if self.sop_reverse:
            turn = -self.sop_leg * min(4,self.sop_reverse)
            self.sop_reverse -= abs(turn)
            if self.sop_reverse == 0:
                self.sop_leg *= -1
        else:
            # Positive angles slope downward to the right. Compensate for the
            # previous four-frame control still propagating through the harness.
            desired = np.clip((109-y)*.85, -35., 25.) * self.sop_leg
            turn = int(np.clip(round((desired-slope-10*self.sop_pending)/10), -4, 4))
            for tx, ty in targets:
                ahead = (tx-250)*self.sop_leg
                if 7 < ahead < 150 and abs(ty-y) < 17:
                    keys.append("Space")
                    break
            # A slow level bomb curves downward; flatter targets require a
            # longer lead until the trajectory points vertically down.
            for tx,ty in targets:
                drop = max(0., ty-y-10)
                lead = math.sqrt(max(0., 72**2-max(0.,72-drop)**2)) + 13
                if ty >= y-3 and abs((tx-250)*self.sop_leg-lead) < 17:
                    keys.append("b")
                    break
        self.sop_pending = turn
        steps = []
        if turn:
            steps.append({"keys": keys+["ArrowRight" if turn>0 else "ArrowLeft"],
                          "duration_frames": abs(turn)})
        if abs(turn) < 4:
            steps.append({"keys": keys,"duration_frames": 4-abs(turn)})
        return Action("sequence", {"steps": steps}, {"event":"flight","turn":turn,
                      "height":round(y),"targets":len(targets),"leg":self.sop_leg})
