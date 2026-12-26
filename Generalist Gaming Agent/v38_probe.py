"""Screen-based probe steering with inertial lookahead."""
import cv2
import numpy as np
from gga.protocol import Action
from v36k_perfect import Agent as SurveyBase


def probe_plane(u, v):
    # Undo perspective in the centered portrait playfield at half resolution.
    pitch = 1 - v / 250
    y = (4.1755 + 4.6053 * pitch) / (.6 * (1.9752 - .3894 * pitch))
    x = (u / 150 - 1) * (4.6053 + .23364 * y) / 2.1445
    return np.array([x, y])


def probe_objects(im):
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    red = ((h > 168) | (h < 3)) & (s > 115) & (v > 70)
    blobs = cv2.connectedComponentsWithStats(red.astype(np.uint8))[2][1:]
    ship = None
    if len(blobs):
        x, y, w, height, area = max(blobs.tolist(), key=lambda b: b[4])
        if area > 45:
            ship = probe_plane(x + w / 2, y + height / 2)
    stone = (((h > 18) & (h < 42) & (v < 210)) |
             ((v < 135) & (s < 75)) | (v < 60)).astype(np.uint8)
    stone[:38] = 0  # trim the health bar
    rocks = []
    for x, y, w, height, area in cv2.connectedComponentsWithStats(stone)[2][1:].tolist():
        if area > 90 and w >= 7 and height >= 7:
            rocks.append(probe_plane(x + w / 2, y + height / 2))
    return ship, rocks


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.probe_due = 0
        self.probe_reset()

    def probe_reset(self):
        self.probe_last = []
        self.probe_pos = np.array([0., 2.])
        self.probe_speed = np.zeros(2)
        self.probe_pending = np.zeros(2)

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("planetary probe" in info.get("description", "").lower()
                and "joystick" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if image is None or image.shape[:2] != (500, 800):
            return Action("skip")
        im = image[:, 250:550]
        _, g, r = cv2.split(im)
        border = (cv2.subtract(r, g) > 42) & (g < 100)
        start = border[366:375, 99:270].sum() > 310 and im[360:430].mean() < 50
        replay = border[204:211, 40:270].sum() > 460 and border[255:263, 40:270].sum() > 460
        if start or replay:
            self.probe_reset()
            if obs.elapsed_s < self.probe_due:
                return Action("skip")
            self.probe_due = obs.elapsed_s + .8
            return Action("click", {"x": 820, "y": 794 if start else 464},
                          {"event": "start" if start else "replay"})

        ship, rocks = probe_objects(im)
        if ship is None:
            ship = self.probe_pos
        tracks = []
        for rock in rocks:
            velocity = np.zeros(2)
            if self.probe_last:
                nearest = min(self.probe_last, key=lambda p: np.sum((rock-p)**2))
                if np.linalg.norm(rock - nearest) < .42:
                    velocity = np.clip((rock - nearest) / 4, -.055, .055)
            tracks.append((rock, velocity))
        self.probe_last = rocks

        # All nine controls share the next four frames already in flight.
        # Simulate four frames of steering followed by coasting to allow braking.
        directions = np.array([(i, j) for i in (0, -1, 1) for j in (0, -1, 1)])
        pos = np.tile(ship, (9, 1))
        speed = np.tile(self.probe_speed, (9, 1))
        cost = np.sum(directions**2, axis=1) * .16
        for frame in range(1, 19):
            target = self.probe_pending if frame <= 4 else directions if frame <= 8 else 0
            speed += .3 * (target - speed)
            pos += .18 * speed
            pos[:, 1] = np.clip(pos[:, 1], 0, 10)
            edge = 2.2 + .1 * pos[:, 1]
            pos[:, 0] = np.clip(pos[:, 0], -edge, edge)
            if frame == 4:
                self.probe_pos = pos[0].copy()
                self.probe_speed = speed[0].copy()
            if frame > 4:
                for rock, velocity in tracks:
                    dist = np.linalg.norm(pos - (rock + frame * velocity), axis=1)
                    cost += 8 * np.maximum(0, 1.55 - dist)**2
        # Keep some room to escape in every direction.
        cost += .26 * pos[:, 0]**2 + .12 * (pos[:, 1] - 4.5)**2
        self.probe_pending = directions[np.argmin(cost)]
        x, y = self.probe_pending
        keys = []
        if x:
            keys.append("ArrowRight" if x > 0 else "ArrowLeft")
        if y:
            keys.append("ArrowUp" if y > 0 else "ArrowDown")
        meta = {"event": "steer" if keys else "coast", "rocks": len(rocks)}
        return Action("sequence", {"steps": [{"keys": keys, "duration_frames": 4}]}, meta)
