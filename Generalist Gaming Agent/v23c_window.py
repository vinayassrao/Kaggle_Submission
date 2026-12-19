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


def orbit_plan(angle, track, objects, previous):
    # The next input arrives about twelve simulation ticks after this view.
    # Each subsequent input frame covers three ticks.
    cost = [[0.,0.] for _ in range(12)]
    for channel,side,r,a in objects:
        candidates = [(math.hypot(r-r0, 82*math.remainder(a-a0,math.tau)),r0,a0)
                      for ch,t,r0,a0 in previous if t==side and ch==channel]
        distance,r0,a0 = min(candidates, default=(999,r,a))
        retreat = abs(a)<.02 and r0>r+2 and distance<18
        if channel==0:
            spins = [-1]
        elif r>89 and distance<32 and abs(math.remainder(a-a0,math.tau))>.04:
            spins = [1 if math.remainder(a-a0,math.tau)>0 else -1]
        else:
            spins = [-1,1]
        danger = [0.]*len(cost)
        for spin in spins:
            to_rim = max(0,round(90-r))
            until_exit = ((-spin*a)%math.tau)/.025 if channel==2 else 999
            for tick in range(13,49):
                if retreat:
                    radius,theta = max(0,r-tick),0
                elif tick<=to_rim:
                    radius,theta = r+tick,a
                elif tick-to_rim<until_exit:
                    radius,theta = 90,a+spin*.025*(tick-to_rim)
                else:
                    radius,theta = 90-(tick-to_rim-until_exit),0
                dist2 = (90-radius)**2+180*radius*(1-math.cos(angle+.025*tick-theta))
                k = (tick-13)//3
                if channel==2:
                    risk = 100 if dist2<20**2 else 8 if dist2<22**2 else 0
                    danger[k] = max(danger[k],risk/len(spins))
                elif dist2 < 18**2:
                    danger[k] = -1.4
        for k,risk in enumerate(danger):
            cost[k][side] += risk
    # Plan over both possible tracks, paying one charge per switch.
    paths = {track:(0., [])}
    for k,row in enumerate(cost):
        paths = {t:min((score + (.94**k)*(row[t]+(last!=t)), route+[t])
                       for last,(score,route) in paths.items()) for t in (0,1)}
    route = min(paths.values())[1]
    # Move at the first decision with a safe landing. Recheck after each input.
    # One decision spans four frames. Include a frame for click latency.
    return next((t for t in route[:5] if t != track), track), cost


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.last_orbits = []
        self.switch_frame = -1
        self.queued_track = None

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
        pending = obs.frame == self.switch_frame and self.queued_track is not None
        if menu and obs.frame <= self.switch_frame:
            return Action("skip")
        event = None
        if menu:
            event = "start"
        elif player:
            t,angle = player
            if pending:
                t = self.queued_track
            target,cost = orbit_plan(angle,t,objects,previous)
            if target != t:
                event = "avoid" if any(row[t]>0 for row in cost[:7]) else "collect"
        if event:
            self.switch_frame = obs.frame+4
            self.queued_track = None if menu else target
            return Action("click",{"x":im.shape[1]//2,"y":im.shape[0]//2},
                          {"event":event})
        return Action("skip")
