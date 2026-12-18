"""Hold a moderate reverse speed and steer from the visible centre stripe."""
import cv2
import numpy as np
from gga.protocol import Action
from v18b_phase import Agent as TrailBase


def drive_line(im):
    # Use the closest section. The distant curve is behind the car.
    b,g,r = cv2.split(im[660:995:10])
    ys, xs = [], []
    for i,mask in enumerate((r>55)&(g>37)&(b<.52*r)&(g<r)):
        col = np.flatnonzero(mask)
        if len(col)>5:
            xs.append((col[2]+col[-3])/2)
            ys.append(160+i*10)
    if len(xs)<7:
        return None
    slope,base = np.polyfit(ys,xs,1)
    return float(slope), float(base-800)


class Agent(TrailBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.drive_start = 0
        self.turn = 0

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("reverse" in desc and "car" in desc and "throttle" in controls
                and "steer" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (1000,1600):
            return Action("skip")
        if np.count_nonzero(im[230:750:4,320:1280:4,1]>190)>130:
            self.drive_start = obs.frame
        age = obs.frame-self.drive_start
        line = drive_line(im)
        correction = 0
        if line:
            offset, angle = line
            correction = offset*160-angle-self.turn*min(1,age/320)*38
        key = "a" if correction < -22 else "d" if correction > 22 else ""
        steer = [key] if key else []
        self.turn = 1 if key=="d" else -1 if key=="a" else 0
        if abs(correction)>120:
            steer.append("ArrowLeft" if key=="a" else "ArrowRight")
            self.turn *= 2
        if age < 320:
            steps = [{"keys":["s"]+steer, "duration_frames":0}]
        else:
            steps = [{"keys":["s"]+steer, "duration_frames":2},
                     {"keys":steer, "duration_frames":0}]
        return Action("sequence", {"steps":steps},
                      {"event":"reverse","age":age,"line":line,"key":key})
