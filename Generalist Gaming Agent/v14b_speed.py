"""Adapt to speed changes and plan short sequences along the green line from visible obstacles and health."""
import cv2
import numpy as np
from gga.protocol import Action
from v13f_contact import Agent as GolfBase


def line_scene(im, expected):
    b, g, r = cv2.split(im)
    blue = (b > 180) & (g > 105) & (r < 90)
    if blue[85:160, 95:540].sum() > 5500:
        return None
    violet = (b > 155) & (r > 65) & (r < 150) & (g < 125)
    stripe = ((g > 150) & (b < 110) & (r < 200)) | violet
    # The player's 32px square stays on the starting row. Its black
    # portion grows from the top as health runs out.
    dark = (r < 50) & (g < 50) & (b < 50)
    band = (dark | blue | violet)[512:544].sum(axis=0)
    coverage = np.convolve(band.astype(float), np.ones(32), 'valid')
    x = int(np.argmax(coverage - abs(np.arange(len(coverage))+16-expected))) + 16
    if coverage[x-16] < 640:
        x = expected
    damage = float(dark[512:544, x-12:x+12].mean())
    # Read the stripe outside the player and exclude the score.
    ys, xs = np.where(stripe[150:508, 64:576])
    centre = int(np.median(xs[-100:]))+65 if len(xs) else 320

    def boxes(mask, minimum):
        stats = cv2.connectedComponentsWithStats(mask[110:576, 64:576].astype(np.uint8))[2]
        return [(int(left+64+w/2), int(top+110+h/2), int(w), int(h))
                for left, top, w, h, area in stats[1:] if area >= minimum]

    hazards = boxes((r > 210) & (g < 193) & (g > 120) & (b < 78), 85)
    heals = [(u, v) for u, v, w, h in boxes(blue, 135) if 12 <= w <= 19 and 12 <= h <= 19]
    return x, centre, damage, hazards, heals


def line_plan(start, centre, damage, hazards, heals, speed):
    # Work backwards to find the best reachable path. At each frame we
    # can stay still or move one 12px step in either direction.
    grid = np.arange(80+(start-80)%12, 561, 12)
    times = np.arange(5, 34)
    distance = abs(grid-centre)
    cost = np.tile((distance > 14) + distance*0.004, (len(times), 1))
    for x, y, w, h in hazards:
        overlap = abs(y+times*speed-528) <= 17+h/2+speed*.45
        cost[overlap] += (abs(grid-x) <= 17+w/2)*32.
    # Credit a pickup once, at the estimated crossing of the player row.
    for x, y in heals:
        k = round((528-y)/speed)-5
        if 0 <= k < len(times):
            cost[k] -= (abs(grid-x) <= 20)*min(23., damage*50+3)
    future = distance*.02
    moves = []
    for row in cost[::-1]:
        total = future+row
        options = np.stack([total, np.roll(total, 1)+.07, np.roll(total, -1)+.07])
        options[1, 0] = options[2, -1] = np.inf
        moves.append(options.argmin(axis=0))
        future = options.min(axis=0)
    pos = int(np.argmin(abs(grid-start)))
    path = []
    for choice in moves[::-1][:4]:
        direction = (0, -1, 1)[choice[pos]]
        path.append(direction)
        pos += direction
    return path


class Agent(GolfBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.line_x = 320
        self.pending_dx = 0
        self.line_speed = 12.
        self.previous_blocks = []

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("green line" in desc and "orange" in desc and "arrow" in controls
                and "space" in controls and "playfield" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if im is None or im.shape[:2] != (640, 640):
            return Action("skip")
        scene = line_scene(im, self.line_x)
        if scene is None:
            self.line_x = 320
            self.pending_dx = 0
            self.line_speed = 12.
            self.previous_blocks = []
            return Action("press_key", {"key": "Space", "hold_ms": 100}, {"event": "start"})
        x, centre, damage, blocks, heals = scene
        rates = [(y-v)/4 for x1, y, w, h in blocks for u, v, a, b in self.previous_blocks
                 if abs(x1-u) <= 1 and abs(w-a)+abs(h-b) <= 3
                 and 40 <= y-v <= 160 and y < 500]
        if rates:
            # A level change can add 3 px/frame all at once. Match the
            # observed displacement instead of rejecting sudden changes.
            self.line_speed = round(float(np.median(rates)))
        self.previous_blocks = blocks
        if (obs.last_action or {}).get("dropped"):
            self.pending_dx = 0
        self.line_x = min(560, max(80, x+self.pending_dx))
        path = line_plan(self.line_x, centre, damage, blocks, heals, self.line_speed)
        self.pending_dx = sum(path)*12
        steps = []
        for direction in path:
            keys = [] if not direction else ["ArrowRight" if direction > 0 else "ArrowLeft"]
            if steps and steps[-1]["keys"] == keys:
                steps[-1]["duration_frames"] += 1
            else:
                steps.append({"keys": keys, "duration_frames": 1})
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps},
                      {"event": "track", "x": x, "centre": centre, "damage": round(damage, 2),
                       "speed": round(self.line_speed, 2), "dx": self.pending_dx})
