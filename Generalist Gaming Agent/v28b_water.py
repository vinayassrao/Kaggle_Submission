"""Read the beach puzzle's speech bubble through word spacing and ink widths."""
import numpy as np
import cv2
from gga.protocol import Action
from v27b_team import Agent as SurveyBase


def lp_clue(im):
    """Return (parent, hair, shirt, shorts) indices or None outside a clue."""
    if im is None or im.shape[:2] != (1000, 1600):
        return None
    # Both the original clue and the correction use a narrow white bubble.
    strip = cv2.cvtColor(im[24:222,22:126], cv2.COLOR_BGR2GRAY)
    lines = (strip.reshape(11,18,104) < 155).any(axis=1)
    words = []
    for line in lines:
        xs = np.flatnonzero(line)
        if not len(xs) or xs[0] <= 0:
            break
        cuts = np.flatnonzero(np.diff(xs)>4)
        starts = xs[np.r_[0,cuts+1]]
        ends = xs[np.r_[cuts,len(xs)-1]]
        words.extend((ends-starts+1).tolist())
    if len(words)<12:
        return None
    # Find the pronoun and first hair word. Reflow across lines does not
    # matter since each word still has the same printed width.
    if 22 <= words[1] <= 26:
        mom = int(words[3]>35)
        i = 6
    elif 36 <= words[1] <= 40:
        mom = int(words[5]>31)
        i = 7
    else:
        return None
    if words[i]<20:
        hair = 0
        i += 1
    else:
        hair = (3 if words[i]<33 else 1) + int(words[i+1]<35)
        i += 2
    i += 2  # hair, wears
    if i+4 >= len(words):
        return None

    def colour(width):
        return int(width>25) + int(width>34) + int(width>42)

    if words[i]<12:
        shirt = 1+colour(words[i+1])
        i += 2
    else:
        shirt = 0
        i += 1
    # The line can wrap after the printed hyphen in T-shirt.
    if i+4 < len(words) and 12 <= words[i] <= 16 and 27 <= words[i+1] <= 31:
        words[i:i+2] = [44]
    if i+3>=len(words) or abs(words[i]-44)>2 or abs(words[i+1]-25)>2:
        return None
    return mom,hair,shirt,colour(words[i+2])


def lp_candidates(im, clue):
    mom,hair,shirt,shorts = clue
    # Use the flat view to compare distances in screen pixels.
    scene = im[:730,200:1120]
    colours = [((0,0,158),(104,97,255)), ((158,0,0),(255,90,90)),
               ((0,150,0),(106,255,106)), ((0,165,180),(91,255,255))]
    masks = [cv2.inRange(scene,low,high) for low,high in colours]
    # Allow for the translucent water over swimming figures.
    if not shirt:
        water = [((146,68,141),(209,119,195)), ((226,72,65),(255,111,116)),
                 ((143,149,69),(205,196,119)), ((137,148,146),(206,198,196))]
        masks[shorts][:,630:] |= cv2.inRange(scene[:,630:],*water[shorts])
    bottom = masks[shorts]
    bright = cv2.inRange(scene,(87,160,194),(155,211,240))
    dark = cv2.inRange(scene,(0,12,25),(51,61,83))
    skin = cv2.inRange(scene,(66,104,140),(166,193,242))
    top = masks[shirt-1] if shirt else skin
    def mass(mask,x,y,w,h):
        return cv2.countNonZero(mask[max(0,y-h):y+h+1,max(0,x-w):x+w+1])

    ranking = []
    for contour in cv2.findContours(bottom,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(contour)
        if y<30 or max(w,h)>65 or cv2.contourArea(contour)<25 or min(w,h)<4:
            continue
        # When both garments have the same colour their masks can touch.
        px,py = x+w//2,y+h//2
        swim = px>630
        if swim and shirt:
            continue
        best = -1000
        for vx,vy in ((0,-1),(-1,0),(1,0)):
            if swim and vy:
                continue
            along = h if vy else w
            across = w if vy else h
            if along<9 or across<5:
                continue
            merged = shirt == shorts+1 and along>31
            shift = (along-20)//2 if merged else 0
            cx,cy = px-shift*vx,py-shift*vy
            tx,ty = cx+vx*22,cy+vy*22
            if vy:
                # Feet lie on a 25-pixel lattice. Shoulders are near 26 px
                # above the waistband, with variation from stature and pose.
                if abs((cx-88+12)%25-12)>8:
                    continue
                sites = [(tx,ty-4,6,9)]
            else:
                sites = [(tx,ty-4,9,5),(tx,ty,8,4)]
            cloth = max(mass(top,*site) for site in sites)
            conflict = max((max(mass(m,*site) for site in sites)
                            for m in masks if m is not top),default=0)
            # Hair may be above the body for a swimmer or a seated pose.
            heads = [(cx,cy-48)] if vy else [(cx+vx*35,cy-17),(cx+vx*43,cy-3)]
            if swim:
                heads = [(cx+vx*29,cy-19)]
            for hx,hy in heads:
                light = mass(bright,hx,hy,10,11)
                brown = mass(dark,hx,hy,10,11)
                face = mass(skin,hx,hy,11,12)
                wanted,other = (light,brown) if hair%2 else (brown,light)
                colour_fit = min(1,wanted/55) - min(1,other/65)
                if not hair:
                    colour_fit = .6-min(1.8,(light+brown)/45)
                size = min(1,along/19)*min(1,across/11)
                score = 3.2*colour_fit+min(1,face/70)+size*2
                if vy:
                    score += max(-3,1-abs(cx-88-round((cx-88)/25)*25)*.6)
                    score += min(1,along/21)
                elif not swim:
                    score += min(1,along/20)
                    if abs((cx-113+12)%25-12)>9:
                        score -= 1.5
                    if across>16:
                        score -= 2
                if swim and across>19:
                    score -= 2
                if shirt:
                    score += 9*min(1,cloth/112)-min(6,conflict/20)
                else:
                    score += 2*min(1,cloth/105)
                    score += 2 if swim else 0
                    score -= min(7,conflict/18) if not swim else 0
                if hair>=3:
                    score += min(1,wanted/150)
                elif hair:
                    score -= min(1,max(0,wanted-85)/80)
                best = max(best,score)
        if best < -9:
            continue
        # Click well within the solid region rather than on its outline.
        crop = bottom[y:y+h,x:x+w]
        pt = cv2.minMaxLoc(cv2.distanceTransform(np.pad(crop,1),cv2.DIST_L2,3))[3]
        ranking.append((round(best,2),x+pt[0]-1+200,y+pt[1]-1))
    return sorted(ranking,reverse=True)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.lp_due = 0
        self.lp_tried = []
        self.lp_target = None
        self.lp_pause = 0

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("crowded beach" in info.get("description","").lower()
                and "lost parent" in info.get("description","").lower()
                and "skip" in info.get("controls","").lower()):
            return super().step(obs,tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.lp_due:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000,1600):
            return Action("skip")
        def click(x,y,event,**data):
            self.lp_due = obs.frame+8
            return Action("click",{"x":x,"y":y},{"event":event,**data})
        if im[25,160,0]>100:
            self.lp_target = None
            # The start and retry button share a distinctive horizontal bar.
            if im[5,5,0]>120:
                band = im[:,185:1410:80,0]
                rows = np.flatnonzero(((band>=89)&(band<119)).sum(axis=1)>13)
                if len(rows)>18:
                    return click(800,int(np.median(rows)),"start")
            return Action("skip",{},{"event":"wait"})
        if im[100,265,2]>248 and im[100,265,0]>123 and im[100,265,1]>196:
            if np.mean(im[74:120,266:306,2])>249:
                return click(1506,18,"flat")
        clue = lp_clue(im)
        if clue is None:
            self.lp_target = None
            self.lp_pause += 1
            if self.lp_pause>=12:
                self.lp_pause = 0
                return click(173,18,"unreadable")
            return Action("skip",{},{"event":"reading"})
        self.lp_pause = 0
        if clue != self.lp_target:
            self.lp_target = clue
            self.lp_tried = []
        for score,x,y in lp_candidates(im,clue):
            if any((x-i)**2+(y-j)**2<22**2 for i,j in self.lp_tried):
                continue
            self.lp_tried.append((x,y))
            return click(x,y,"match",clue=clue,fit=score,attempt=len(self.lp_tried))
        self.lp_target = None
        return click(173,18,"pass",clue=clue)
