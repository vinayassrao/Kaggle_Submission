"""Predict encounters on two circular tracks from the screenshot."""
import math
import cv2
import numpy as np
from gga.protocol import Action
from v22h_adaptive import Agent as SurveyBase


def orbit_view(im):
    if im is None:
        return False, None, []
    h,w = im.shape[:2]
    scale = h/480
    mid = w//2
    prompt = im[int(.42*h):int(.58*h):2, mid-int(.12*h):mid+int(.12*h):2]
    if cv2.countNonZero(cv2.inRange(prompt,(0,40,40),(32,255,255)))>120:
        return True, None, []
    player, area = None, 0
    objects = []
    for track in (0,1):
        y0 = int((.25+.5*track)*h)
        half = round(103*scale)
        patch = im[y0-half:y0+half:2,mid-half:mid+half:2]
        for channel in (1,2,0):
            lo,hi = [0]*3,[95]*3
            lo[channel],hi[channel] = 155,255
            mask = cv2.inRange(patch,tuple(lo),tuple(hi))
            for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                (x,y),size = cv2.minEnclosingCircle(contour)
                r = math.hypot(x*2-half,y*2-half)/scale
                angle = math.atan2(y*2-half,x*2-half)
                if channel==1:
                    if 83<r<97 and size>6 and size>area:
                        player,area = (track,angle),size
                elif 30<r<95 and size>3:
                    objects.append((channel,track,r,angle))
    return False, player, objects


def encounters(angle, objects, previous):
    danger, bonus = [99,99],[99,99]
    for channel,track,r,a in objects:
        matches = [(abs(r-r0)+75*abs(math.remainder(a-a0,2*math.pi)),r0,a0)
                   for ch,t,r0,a0 in previous if t==track and ch==channel]
        dist,oldr,olda = min(matches, default=(999,r,a))
        if abs(a)<.02 and (r<87 or oldr>r+1):
            continue
        if channel==2 and (dist>38 or r<89 or abs(a-olda)<.03):
            spins = (-1,1)
        else:
            spins = (-1,) if channel==0 or math.remainder(a-olda,2*math.pi)<0 else (1,)
        for spin in spins:
            for tick in range(11,43):
                radius = min(90,r+tick)
                arc = spin*.025*max(0,tick-(90-r))
                delta = angle+.025*tick-a-arc
                d2 = (90-radius)**2+180*radius*(1-math.cos(delta))
                if d2 < (22 if channel==2 else 18)**2:
                    hits = danger if channel==2 else bonus
                    hits[track] = min(hits[track],tick)
                    break
    return danger,bonus


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.last_orbits = []
        self.switch_frame = -1

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        if not ("two spaces" in desc and "red enemies" in desc and
                "switch" in info.get("controls","").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        menu,player,objects = orbit_view(im)
        previous,self.last_orbits = self.last_orbits,objects
        if obs.frame <= self.switch_frame:
            return Action("skip")
        event = None
        if menu:
            event = "start"
        elif player:
            t,angle = player
            danger,bonus = encounters(angle,objects,previous)
            if danger[t]<=29 and danger[1-t]>danger[t]+3:
                event = "avoid"
            elif bonus[1-t]<=27 and danger[1-t]>38 and bonus[t]>27:
                event = "collect"
        if event:
            self.switch_frame = obs.frame+4
            return Action("click",{"x":im.shape[1]//2,"y":im.shape[0]//2},
                          {"event":event})
        return Action("skip")
