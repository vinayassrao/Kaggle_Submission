"""Nine Lives visual controls. Estimate motion on the 960 by 540 playfield."""
import cv2
import numpy as np
from gga.protocol import Action
from v25f_team import Agent as SurveyBase


def nine_spots(image, low, high, amin, amax):
    mask = cv2.inRange(image, low, high)
    return [(x+w/2, y+h/2) for c in cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if amin <= cv2.contourArea(c) <= amax
        for x,y,w,h in (cv2.boundingRect(c),)]


def nine_view(image):
    frame = cv2.resize(image[:900], (960,540), interpolation=cv2.INTER_AREA)
    if cv2.countNonZero(cv2.inRange(frame[175:365,220:740],
                                    (208,208,208),(255,255,255))) > 500:
        return None
    eyes = nine_spots(frame,(0,136,0),(115,255,115),1,23)
    cat = next((np.array([(x+u)/2, (y+v)/2+1]) for x,y in eyes for u,v in eyes
                if 6 < u-x < 10 and abs(y-v)<1.6 and y<535 and x<950 and
                np.max(frame[int(y)+4,int(x)+4])<62), None)
    bites = nine_spots(frame,(0,202,216),(118,255,255),90,300)
    cheese = np.array(bites[0]) - [0,1] if bites else None
    red = nine_spots(frame,(0,0,175),(96,96,255),360,4500)
    dogs = np.array(red,dtype=float).reshape(-1,2)
    dogs[:,1] += 5
    # Touching dogs may form a single red region. Split by the white eye pairs.
    whites = nine_spots(frame,(164,164,164),(255,255,255),4,40)
    for x,y in whites:
        for u,v in whites:
            if 9<u-x<15 and abs(y-v)<2 and y>18:
                d = np.array([(x+u)/2,(y+v)/2+2])
                if not len(dogs) or np.min(np.linalg.norm(dogs-d,axis=1))>9:
                    dogs = np.vstack([dogs,d])
    return cat,cheese,dogs

NINE_AXES = np.array([(x,y) for x in (-1,0,1) for y in (-1,0,1)])
NINE_PLAN = np.array([[a]*8+[b]*16 for a in NINE_AXES for b in NINE_AXES])
NINE_TIME = np.arange(1,25)


def nine_motion(v, controls):
    # Axis acceleration, friction and displacement cap per displayed frame.
    coeff = .84**NINE_TIME
    weighted = controls*(.588/coeff[:,None])
    return (np.cumsum(weighted,axis=1)+v)*coeff[:,None]


def nine_choose(cat, velocity, queued, cheese, dogs, old):
    # First account for four frames already queued in the input pipeline.
    for _ in range(4):
        velocity = .84*(velocity+.7*queued)
        cat = np.clip(cat+np.clip(velocity,-3.2,3.2), [16,16],[944,524])
    speeds = nine_motion(velocity,NINE_PLAN)
    pos = cat + np.cumsum(np.clip(speeds,-3.2,3.2),axis=1)
    pos = np.clip(pos,[16,16],[944,524])
    dx,dy = np.abs(pos-cheese).transpose(2,0,1)
    distance = np.maximum(dx,dy)+.28*np.minimum(dx,dy)
    loss = distance[:,-1]+.45*distance[:,7]+.35*distance[:,15]
    touch = dx*dx+dy*dy < 24**2
    loss -= (touch*(85-NINE_TIME)).max(axis=1)
    if len(dogs):
        drift = np.zeros_like(dogs)
        if len(old):
            gap = dogs[:,None,:]-old[None,:,:]
            nearest = (gap**2).sum(axis=2).argmin(axis=1)
            drift = np.clip((dogs-old[nearest])/4,-2.2,2.2)
            drift[np.linalg.norm(dogs-old[nearest],axis=1)>16] = 0
        forecast = dogs[:,None,:]+drift[:,None,:]*(4+NINE_TIME[:,None])
        # Evaluate minimum clearance and favour routes with a safe return.
        ddx = pos[:,None,:,0]-forecast[None,:,:,0]
        ddy = pos[:,None,:,1]-forecast[None,:,:,1]
        margin = np.sqrt((ddx*ddx+ddy*ddy).min(axis=1))
        danger = np.maximum(0,57-margin)
        loss += (danger**2*(.25-.006*NINE_TIME)).max(axis=1)
        loss += ((margin < 37)*(700-20*NINE_TIME)).max(axis=1)
    return NINE_PLAN[loss.argmin(),0],velocity


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.nine_vel = np.zeros(2)
        self.nine_keys = np.zeros(2)
        self.nine_old = np.empty((0,2))
        self.nine_food = np.array([480.,270.])

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description","").lower()
        if not ("black cat" in desc and "cheese" in desc and "dogs" in desc
                and "wasd" in info.get("controls","").lower()):
            return super().step(obs,tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        image = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (1000,1600):
            return super().step(obs,tools)
        view = nine_view(image)
        if view is None:
            self.nine_vel[:] = 0
            self.nine_keys = np.zeros(2)
            self.nine_old = np.empty((0,2))
            return Action("press_key",{"key":"Space","hold_ms":100},{"event":"start"})
        cat,cheese,dogs = view
        if cat is None:
            return Action("skip",{},{"event":"missing"})
        if cheese is not None:
            self.nine_food = cheese
        if np.linalg.norm(cat-[480,270]) < 1.5:
            self.nine_vel[:] = 0
        self.nine_keys,self.nine_vel = nine_choose(
            cat,self.nine_vel,self.nine_keys,self.nine_food,dogs,self.nine_old)
        self.nine_old = dogs
        x,y = self.nine_keys
        keys = [key for key in (("","d","a")[x],("","s","w")[y]) if key]
        return Action("sequence",{"steps":[{"keys":keys,"duration_frames":0}]},
                      {"event":"chase", "cat":cat.tolist(), "dogs":len(dogs),
                       "target":self.nine_food.tolist(), "visible":cheese is not None})
