"""Avoid contact with a boosted ball by moving the paired paddles."""
import cv2
import numpy as np
from v32_patrol import Agent as SurveyBase
from gga.protocol import Action


def bo_read(jpeg):
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if im is None or im.shape[:2] != (500, 800):
        return None, {}

    def boxes(color):
        mask = cv2.inRange(im, tuple(i-14 for i in color), tuple(i+14 for i in color))
        for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            yield (x+w/2-40)/1.875, (y+h/2-16)/1.875, w, h, cv2.contourArea(c)

    ball = None
    for x, y, w, h, area in boxes((98, 84, 74)):
        if 6 <= w <= 12 and 6 <= h <= 12 and area >= 25 and 1 < x < 383 and 1 < y < 255:
            ball = x, y
            break
    bars = {}
    for color, sign in [((53, 193, 89), 1), ((59, 82, 36), -1)]:
        for x, y, w, h, area in boxes(color):
            if area < 370:
                continue
            if w > 52 and w > 2*h:
                bars[0, int(y > 128)] = x, sign
            elif h > 52 and h > 2*w:
                bars[1, int(x > 192)] = y, sign
    return ball, bars


def bo_steer(ball, previous, bars, held):
    if not ball or not previous:
        return []
    keys = []
    for axis, left, right, span, depth in [(0, "ArrowLeft", "ArrowRight", 384, 256),
                                            (1, "ArrowUp", "ArrowDown", 256, 384)]:
        # Use only the first impending impact on this pair of edges.
        cross = 1 - axis
        speed = (ball[cross] - previous[cross]) / 4
        side = int(speed > 0)
        if abs(speed) < .5 or (axis, side) not in bars:
            continue
        gap = depth - ball[cross] if side else ball[cross]
        eta = (gap - 15) / (abs(speed) + 2)
        if eta < 1 or eta > 15:
            continue
        along = (ball[axis] - previous[axis]) / 4
        predicted = (ball[axis] + along * eta) % (2 * span)
        predicted = min(predicted, 2 * span - predicted)
        center, sign = bars[axis, side]
        center += 4 * sign * (-3 if left in held else 3 if right in held else 1)
        if abs(predicted-center) > 58:
            continue
        # Avoid sending the bar into a corner where its direction flips.
        direction = 1 if center > predicted else -1
        if center < 36:
            direction = 1
        if center > span - 36:
            direction = -1
        keys.append(right if sign * direction > 0 else left)
    return keys


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.bo_last = None

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("avoidance game with paddles" in info.get("description", "").lower()
                and "speeds up the ball" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        ball, bars = bo_read(obs.image)
        steer = bo_steer(ball, self.bo_last, bars, obs.held.get("keys", []))
        self.bo_last = ball
        # A Space tap starts or retries on the title and boosts during play.
        steps = [{"keys": steer + extra, "duration_frames": 1}
                 for extra in (["Space"], [], ["Space"], [])]
        return Action("sequence", {"steps": steps},
                      {"event": "avoid" if steer else "boost", "ball": ball, "bars": len(bars)})
