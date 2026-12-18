"""Intercept red ships and dodge incoming volleys from a left-side patrol."""
import cv2
import numpy as np
from gga.protocol import Action
from v16_centered import Agent as BoardBase


def fleet_view(image):
    # Half scale. Pair wing panels by closing gaps vertically.
    b, g, r = cv2.split(image[:900:2, ::2])
    white = (r > 185) & (g > 185) & (b > 185)
    if white[30:59, 155:640].sum() > 1900 and white[303:325, 358:436].sum() > 230:
        return None
    green = cv2.inRange(image[:900:2, ::2], (0, 125, 40), (115, 255, 169))
    green[:19, :240] = 0
    pilot = None
    best = 0
    for x,y,w,h,a in cv2.connectedComponentsWithStats(green)[2][1:]:
        if a < 28 or a > 150:
            continue
        u, v = int(x+w//2), int(y+h//2)
        lights = white[max(v-15,0):v+16, max(u-15,0):u+16].sum()
        if lights > 34 and a+lights > best:
            best = a+lights
            pilot = (2*u, 2*v)
    red = ((r > 133) & (g < 92) & (b < 97)).astype(np.uint8)
    wings = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((13, 2), np.uint8))
    rivals = [(int(2*x+w),int(2*y+h)) for x,y,w,h,a in
              cv2.connectedComponentsWithStats(wings)[2][1:] if a >= 88 and h >= 17 and w < 48]
    blue = ((b > 140) & (r < 90) & (g > 95)).astype(np.uint8)
    shots = []
    for c in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < 15:
            continue
        (u,v), (w,h), angle = cv2.minAreaRect(c)
        if max(w,h)<9 or min(w,h)>7:
            continue
        theta = np.radians(angle if w>h else angle+90)
        vx, vy = np.cos(theta), np.sin(theta)
        if vx > 0:
            vx, vy = -vx, -vy
        shots.append((2*u,2*v,37.5*vx,37.5*vy))
    # Shield and paired-shot icons are compact, stationary shapes.
    loot = []
    for kind,mask in enumerate(((r>205)&(g>220)&(b>222), (r>205)&(g>150)&(b<115))):
        for x,y,w,h,a in cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]:
            if 7<=w<=12 and 7<=h<=12 and 24<=a<=84 and y>42 and 120<x<450:
                loot.append((int(x*2+w),int(y*2+h),kind))
    boss = None
    # The large ship has separated wings. Their joint centroid tracks
    # the middle of the hull better than either wing alone.
    yy,xx = np.where(red[:,600:])
    if 1500 < len(xx) < 2700 and 84 < np.ptp(yy) < 115 and np.ptp(xx)<120:
        boss = (int(1200+2*xx.mean()),int(2*yy.mean()))
    return pilot, rivals, shots, loot, boss


class Agent(BoardBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.fleet_reset()

    def fleet_reset(self):
        self.ship = (800,550)
        self.ship_dir = -1
        self.ship_cmd = (0,0)
        self.rivals = []
        self.loot_prev = []
        self.pick = None
        self.pick_end = 0
        self.last_boss = None

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description","").lower()
        controls = info.get("controls","").lower()
        if not ("ship" in desc and "kill" in desc and "aim" in controls
                and "fire" in controls and "fly" in controls):
            return super().step(obs,tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000,1600):
            return Action("skip")
        scene = fleet_view(im)
        if scene is None:
            self.fleet_reset()
            return Action("click", {"x":800,"y":625}, {"event":"play"})
        pilot, rivals, shots, loot, boss = scene
        x,y = pilot or self.ship
        # Account for the previous command still in flight.
        px = min(1560,max(40,x+72*self.ship_cmd[0]))
        py = min(860,max(40,y+72*self.ship_cmd[1]))
        self.ship = (px,py)
        # Stay on the quieter side until a volley or a formation approaches.
        if py < 110:
            self.ship_dir = -1
        elif py > 790:
            self.ship_dir = 1
        for u,v in rivals:
            if px < u < px+240 and abs(v-(40 if self.ship_dir<0 else 860)) < 110:
                self.ship_dir *= -1
                break
        for u,v,vx,vy in shots:
            if vx < -3 and 6 < (px-u)/vx < 14 and abs(v+vy*(px-u)/vx-py)<80:
                self.ship_dir = 1 if py<450 else -1
                break
        options = []
        for direction in (-1,0,1):
            cost = 0 if direction==self.ship_dir else 1.5
            if direction==0:
                cost += 2
            for u,v,vx,vy in shots:
                if vx >= -3:
                    continue
                t = (px-u)/vx
                if 4 < t < 19:
                    gap = abs(v+vy*t-min(860,max(40,py+18*direction*(t-4))))
                    cost += max(0,75-gap)*(19-t)/60
            # A slow enemy hull can occupy our lane for several decisions.
            # Compare continuing, braking and reversing before committing.
            for u,v in rivals:
                if not px-20 < u < px+200:
                    continue
                for t in (5,8,11,14,17):
                    separation = abs(u-7.5*t-px)
                    if separation >= 71:
                        continue
                    gap = abs(v-min(860,max(40,py+18.75*direction*(t-4))))
                    if gap < 80:
                        cost += (80-gap)*(71-separation)*(22-t)/2000
            options.append((cost,direction))
        dy = min(options)[1]
        dx = -1 if px>48 else 0
        stable = [(u,v,k) for u,v,k in loot if any(abs(a-u)+abs(b-v)<5 and k==j
                  for a,b,j in self.loot_prev)]
        self.loot_prev = loot
        if self.pick is None and stable and obs.frame>self.pick_end:
            self.pick = min(stable,key=lambda item: abs(px-item[0])+abs(py-item[1]))
            self.pick_end = obs.frame+84
        if self.pick is not None:
            u,v,k = self.pick
            if obs.frame>self.pick_end or not any(abs(u-a)+abs(v-b)<9 for a,b,j in loot):
                self.pick = None
                self.pick_end = obs.frame+40
            else:
                dx = int(np.sign(u-px)) if abs(px-u)>34 else 0
                dy = int(np.sign(v-py)) if abs(py-v)>34 else 0
        self.ship_cmd = (dx,dy)
        keys = (["a" if dx<0 else "d"] if dx else []) + (["s" if dy>0 else "w"] if dy else [])
        target = (900,450)
        best = 1e9
        for u,v in rivals:
            if u<px-50:
                continue
            vx,vy = -7.5,0
            if self.rivals:
                a,b = min(self.rivals,key=lambda p: (u+30-p[0])**2+(v-p[1])**2)
                if abs(a-u-30)<18 and abs(b-v)<50:
                    vx,vy = (u-a)/4,(v-b)/4
            t = 6+np.hypot(u-px,v-py)/48
            tx,ty = u+vx*t,v+vy*min(t,10)
            d = np.hypot(tx-px,ty-py-36*dy)
            if d<best and tx>px+10:
                best,target = d,(int(tx),int(np.clip(ty,10,890)))
        if boss:
            u,v = boss
            if self.last_boss and abs(v-self.last_boss[1])<70:
                # Measured vertical oscillation is about 210 frames per cycle.
                phase = .03*(6+max(0,u-px)/37.5)
                slope = (v-self.last_boss[1])/4
                v = int(450+(v-450)*np.cos(phase)+slope*np.sin(phase)/.03)
            target = (u,min(850,max(50,v)))
        self.last_boss = boss
        self.rivals = rivals
        step = {"keys":keys,"buttons":["left"],"x":target[0],"y":target[1],"duration_frames":0}
        return Action("sequence",{"steps":[step]},
                      {"event":"patrol","ship":pilot,"aim":target,"rivals":len(rivals),"shots":len(shots),"pick":self.pick,"boss":boss})
