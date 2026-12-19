"""Match flat-colour silhouettes and drag each piece onto its grey twin."""
import cv2
import numpy as np
from gga.protocol import Action
from v21d_survey import Agent as SurveyBase


def silhouette_pairs(image):
    if image is None:
        return []
    height, width = image.shape[:2]
    top = int(.11 * height)
    board = image[top:]
    kernel = np.ones((7,7), np.uint8)
    delta = cv2.subtract(cv2.dilate(board, kernel), cv2.erode(board, kernel))
    flat = cv2.inRange(delta, (0,0,0), (9,9,9))
    grey = cv2.inRange(board, (80,80,80), (90,90,90))
    groups = []
    for layer in (flat & ~grey, flat & grey):
        parts = []
        for contour in cv2.findContours(layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h = cv2.boundingRect(contour)
            if min(w,h) < 18 or cv2.contourArea(contour) < 400:
                continue
            patch = layer[y:y+h,x:x+w]
            pos = cv2.minMaxLoc(cv2.distanceTransform(patch, cv2.DIST_L2, 3))[3]
            point = (x+pos[0], top+y+pos[1])
            thumb = cv2.resize(patch, (32,32), interpolation=cv2.INTER_AREA)
            parts.append((point, w, h, thumb))
        groups.append(parts)
    pieces, holes = groups
    options = []
    for i, (p,w,h,a) in enumerate(pieces):
        for j, (q,u,v,b) in enumerate(holes):
            diff = (abs(w-u)+abs(h-v))/max(w,h)
            if diff < .25:
                error = diff + cv2.norm(a,b,cv2.NORM_L1)/(255*1024)
                options.append((error,i,j))
    used, filled, pairs = set(), set(), []
    for error,i,j in sorted(options):
        if i not in used and j not in filled and error < .22:
            pairs.append((pieces[i][0],holes[j][0]))
            used.add(i)
            filled.add(j)
    return pairs


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.shape_due = 0

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("shapes" in desc and "hole" in controls and "outline" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.shape_due:
            return Action("skip")
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        pairs = silhouette_pairs(image)[:50]
        steps = []
        for (x,y),(u,v) in pairs:
            steps.extend([
                {"x":x,"y":y,"buttons":["left"],"duration_frames":1},
                {"x":u,"y":v,"buttons":["left"],"duration_frames":1},
                {"x":u,"y":v,"buttons":[],"duration_frames":1},
            ])
        self.shape_due = obs.frame + len(steps) + 6
        if not steps:
            return Action("skip", {}, {"event":"no_pairs"})
        return Action("sequence", {"steps":steps}, {"event":"match", "pairs":len(pairs)})
