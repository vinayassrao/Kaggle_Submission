"""Project falling objects onto the player row and search reachable safe paths."""
import cv2
import numpy as np
from gga.protocol import Action
from v34c_defend import Agent as SurveyBase


def drop_screen(jpeg):
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.shape[:2] != (1000, 1600):
        return None, None
    board = im[8:488, 560:1040]
    b, g, r = cv2.split(board[451:466])
    orange = (cv2.subtract(r, b) > 85) & (g > 65)
    _, xs = np.where(orange)
    player = float(np.median(xs)) / 1.875 if len(xs) > 9 else None
    mask = cv2.inRange(board, (0, 0, 0), (105, 105, 105))
    return mask, player


def drop_template(mask):
    # Learn from an isolated silhouette on the visible board.
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 29 <= w <= 32 and 29 <= h <= 32 and y < 410 and x < 449:
            return mask[y:y+31, x:x+31].copy()
    return None


def drops(mask, template):
    if mask is None or template is None:
        return []
    padded = cv2.copyMakeBorder(mask, 0, 19, 0, 2, cv2.BORDER_CONSTANT)
    fit = cv2.matchTemplate(padded, template, cv2.TM_CCORR_NORMED)
    peaks = cv2.dilate(fit, np.ones((17, 17), np.uint8))
    ys, xs = np.where((fit == peaks) & (fit > .80))
    return [(float(x+15)/1.875, float(y)/1.875) for y, x in zip(ys, xs)
            if y < 449]


def drop_path(player, objects, earlier, delay_move, drift, buffer):
    # One input frame contains three simulation ticks. Account for the
    # four frames of already scheduled movement before the new decision.
    horizon = 38
    locations = np.arange(6, 250.25, .5, dtype=np.float32)
    costs = np.zeros((horizon, len(locations)), np.float32)
    for x, y in objects:
        if y < 10:
            continue
        fits = [(abs(x-u), (y-v)/9) for u, v in earlier
                if abs(x-u) <= 2 and 8 <= y-v <= 27]
        if not fits:
            continue
        velocity = max(1.1, min(2.8, round(min(fits)[1], 1)))
        a = max(0, int((222-y) / (3*velocity)) - 4)
        b = min(horizon, int((258-y) / (3*velocity)) - 3)
        if b <= a:
            continue
        dist = np.abs(locations - x)
        costs[a:b] += np.maximum(0, 26-dist) + (dist < buffer)*500
    # Backward dynamic programming. Moving 4.5 px per frame is approximated
    # by nine half-pixel grid cells. Bias the path toward an edge.
    policy = []
    future = np.zeros(len(locations), np.float32)
    for i in reversed(range(horizon)):
        stride = 9
        total = costs[i] + future*.95 + (250-locations if drift > 0 else locations)*.018
        candidates = np.stack((total, np.r_[total[stride:], np.repeat(total[-1], stride)] + .18,
                               np.r_[np.repeat(total[0], stride), total[:-stride]] + .18))
        future = candidates.min(axis=0)
        policy.append(candidates.argmin(axis=0))
    x = max(0, min(488, round(2*(player + delay_move - 6))))
    plan = []
    for i in range(4):
        d = (0, 1, -1)[policy[-1-i][x]]
        x = max(0, min(488, x+d*9))
        plan.append(d)
    return plan


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.drop_shape = None
        self.drop_prev = None
        self.drop_attempt = 0
        self.drop_stall = 0
        self.drop_delay = 0

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("fall from the ceiling" in info.get("description", "").lower()
                and "left and right arrow" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        mask, player = drop_screen(obs.image)
        if mask is None or player is None or len(obs.frames) < 4:
            self.drop_delay = 0
            return Action("skip")
        if self.drop_shape is None:
            self.drop_shape = drop_template(mask)
        objects = drops(mask, self.drop_shape)
        earlier = drops(drop_screen(obs.frames[-4][1])[0], self.drop_shape)
        # A discontinuous return to center identifies an automatic restart.
        if abs(player-126) < 23 and self.drop_prev is not None and abs(player-self.drop_prev) > 30:
            self.drop_attempt += 1
            self.drop_delay = 0
        # On a browser reload a held arrow can be lost. Force a fresh
        # key transition if the avatar stays at spawn through a move.
        if abs(player - 126) < 1 and abs(self.drop_delay) >= 9:
            self.drop_stall += 1
        else:
            self.drop_stall = 0
        self.drop_prev = player
        if self.drop_stall >= 2:
            self.drop_delay = self.drop_stall = 0
            self.drop_attempt += 1
            return Action("sequence", {"steps": [{"keys": [], "duration_frames": 1}]},
                          {"event": "unstick", "attempt": self.drop_attempt})
        # Change the preferred edge and clearance on successive retries.
        drift = 1 if self.drop_attempt % 2 == 0 else -1
        buffer = (16, 14.5, 15, 14, 15.5)[(self.drop_attempt//2) % 5]
        plan = drop_path(player, objects, earlier, self.drop_delay, drift, buffer)
        self.drop_delay = sum(plan)*4.5
        controls = {0: [], 1: ["ArrowRight"], -1: ["ArrowLeft"]}
        steps = [{"keys": controls[d], "duration_frames": 1} for d in plan]
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps},
                      {"event": "dodge", "center": player, "seen": len(objects), "path": plan, "attempt": self.drop_attempt})
