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
    return pilot, rivals, shots


def patrol_route(y, velocity, pending, preferred, rivals, shots):
    """Roll out the queued input and three four-frame decisions."""
    paths = np.indices((3,3,3)).reshape(3,-1)-1
    pos = np.full(27,float(y))
    speed = np.full(27,float(velocity))
    cost = (paths[0]!=preferred)*.85+(paths==0).sum(axis=0)*.45
    cost += (paths[1:]!=paths[:-1]).sum(axis=0)*.28
    # Restrict the collision calculation to threats crossing the left lane.
    threats = [(u,v,-7.5,0,66,74) for u,v in rivals if u<245]
    threats += [(u,v,vx,vy,51,56) for u,v,vx,vy in shots if u<750]
    for t in range(1,17):
        move = pending if t<=4 else paths[(t-5)//4]
        speed = np.where(move==0, speed*.59, np.clip(speed+move*12,-18.75,18.75))
        pos = np.clip(pos+speed,40,860)
        speed[(pos==40)|(pos==860)] = 0.
        if t==4:
            forecast = int(pos[0])
        if t<=4:
            continue
        for x0,y0,vx,vy,w,h in threats:
            dx = abs(x0+t*vx-40)
            if dx>w:
                continue
            clearance = abs(pos-(y0+t*vy))
            cost += np.maximum(0,1-clearance/h)*(1-dx/w)*(22-t)
            cost += (clearance<h*.64)*(dx<w*.68)*(22-t)
        cost += ((pos<75)|(pos>825))*.12
    return int(paths[0,np.argmin(cost)]), forecast


class Agent(BoardBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.fleet_reset()

    def fleet_reset(self):
        self.last_ship_y = None
        self.ship = (800,550)
        self.ship_dir = -1
        self.ship_cmd = (0,0)
        self.rivals = []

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
        pilot, rivals, shots = scene
        x,y = pilot or self.ship
        # Account for the previous command still in flight.
        px = max(40,x+72*self.ship_cmd[0])
        py = min(860,max(40,y+72*self.ship_cmd[1]))
        self.ship = (px,py)
        if py < 135:
            self.ship_dir = 1
        elif py > 765:
            self.ship_dir = -1
        velocity = 0
        if self.last_ship_y is not None:
            velocity = float(np.clip((y-self.last_ship_y)/3,-18.75,18.75))
        self.last_ship_y = y
        dy, py = patrol_route(y,velocity,self.ship_cmd[1],self.ship_dir,rivals,shots)
        self.ship = (px,py)
        dx = -1 if px>48 else 0
        self.ship_cmd = (dx,dy)
        keys = (["a"] if dx else []) + (["s" if dy>0 else "w"] if dy else [])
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
        self.rivals = rivals
        step = {"keys":keys,"buttons":["left"],"x":target[0],"y":target[1],"duration_frames":0}
        return Action("sequence",{"steps":[step]},
                      {"event":"patrol","ship":pilot,"aim":target,"rivals":len(rivals),"shots":len(shots)})
