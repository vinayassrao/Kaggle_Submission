"""Plan single-cell taps around the advancing line heads and their trails."""
import cv2
import numpy as np
from gga.protocol import Action
from v17f_flank import Agent as FleetBase


def read_trails(im):
    # 49 visible columns, 8 rows. Sample cell centres, clear of JPEG edges.
    b,g,r = cv2.split(im[389:628:34,338:926:12])
    player = np.argwhere((g>65)&(r<55)&(b<55))
    if len(player)!=1:
        return None
    y,x = map(int,player[0])
    return (y,x), r>92, (r>95)&(r<190)&(g<110)


def line_risks(heads):
    # Paint a danger map for each of the next few board updates. A line
    # can bounce off an edge and can turn several times in a single tick.
    mass = heads.astype(float)
    risk = []
    for _ in range(6):
        step = np.zeros_like(mass)
        step[:-1,:-1] += mass[1:,1:]*.38
        step[-2,:-1] += mass[-1,1:]*.38
        step[1:,:-1] += mass[:-1,1:]*.18
        step[1,:-1] += mass[0,1:]*.18
        step[2:,:-2] += mass[:-2,2:]*.075
        step[:,1:] += mass[:,:-1]*.12
        step += mass*.16
        step[:,47:] += .04
        risk.append(step)
        mass = step
    return risk


TAP_GRID = (("",0,0), ("d",0,1), ("a",0,-1), ("w",-1,0), ("s",1,0))


def plan_taps(pos, blocked, heads):
    hazards = line_risks(heads)
    # Backward search. Two one-frame taps, each followed by a release.
    x = np.arange(49)[None,:]
    reward = np.minimum(x,24)*.055 - np.maximum(0,x-24)*.1
    best = np.zeros_like(blocked,dtype=float)
    decisions = []
    for i in range(9,-1,-1):
        k = min(4,1+i*2//5)
        danger = hazards[k] + .7*hazards[k-1] + .4*hazards[k+1]
        values = best*.91 + reward - danger*80
        values[blocked] = -500
        options = [values]
        for key,dy,dx in TAP_GRID[1:]:
            v = np.roll(values,(-dy,-dx),axis=(0,1))-.12
            if dy:
                v[-1 if dy>0 else 0,:] = -1000
            if dx:
                v[:,-1 if dx>0 else 0] = -1000
            options.append(v)
        decisions.append(np.argmax(options,axis=0))
        best = np.max(options,axis=0)
    y,x = pos
    keys = []
    for choice in decisions[::-1][:2]:
        key,dy,dx = TAP_GRID[choice[y,x]]
        keys.append(key)
        y,x = y+dy,x+dx
    return keys


class Agent(FleetBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.trail_pending = []

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description","").lower()
        controls = info.get("controls","").lower()
        if not ("lines" in desc and "scroll" in desc and "cut attack" in controls
                and "cell" in controls and "space" in controls):
            return super().step(obs,tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000,1600):
            return Action("skip")
        board = read_trails(im)
        if board is None:
            self.trail_pending = []
            return Action("press_key",{"key":"Space","hold_ms":50},{"event":"start"})
        (y,x), blocked, heads = board
        pos = (y,x)
        if not (obs.last_action or {}).get("dropped"):
            for tap in self.trail_pending:
                _,dy,dx = next(move for move in TAP_GRID if move[0]==tap)
                y = min(7,max(0,y+dy))
                x = min(48,max(0,x+dx))
        self.trail_pending = plan_taps((y,x),blocked,heads)
        steps = []
        for key in self.trail_pending:
            # Keep keydown away from the screenshot boundary.
            steps.extend([{"keys":[],"duration_frames":1},
                          {"keys":[key] if key else [],"duration_frames":1}])
        steps.append({"keys":[],"duration_frames":0})
        return Action("sequence",{"steps":steps},
                      {"event":"navigate","pos":pos,"queued":[y,x],"taps":self.trail_pending,
                       "heads":int(heads.sum())})
