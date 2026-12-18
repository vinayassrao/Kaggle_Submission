"""V13 with small target recovery and transfer power adaptation."""
import cv2
import numpy as np
from gga.protocol import Action
from v13_gravity_golf import Agent as GravityBase, golf_view, golf_hold


def recover_target(im, planets, balls, marker):
    """Use the red arc to distinguish a small goal planet from the ball."""
    if marker is None or not len(planets):
        return planets, balls
    distance = np.linalg.norm(planets[:, :2]-marker, axis=1)
    if min(abs(distance-planets[:, 2])) < 4:
        return planets, balls
    x, y = np.rint(marker).astype(int)
    l, t = max(0, x-30), max(0, y-30)
    patch = im[t:y+31, l:x+31]
    green, red = patch[:, :, 1], patch[:, :, 2]
    # The isolated ball has a white outline. Only the goal contains the arc.
    color = cv2.subtract(red, green) > 32
    _, labels = cv2.connectedComponents(((green > 75) | color).astype(np.uint8))
    ids = labels[color]
    if not len(ids):
        return planets, balls
    yy, xx = np.where(labels == np.bincount(ids).argmax())
    if len(xx) < 10:
        return planets, balls
    pts = np.c_[xx+l+.5, yy+t+.5]
    # Search along candidate normals from the arc. This also separates
    # touching circles when the ball has landed on the tiny planet.
    angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
    rays = np.c_[np.cos(angles), np.sin(angles)]
    radii = np.arange(3., 14., .5)
    centers = marker + (radii[:, None, None]*rays).reshape(-1, 2)
    radius = np.repeat(radii, len(rays))
    dist = np.linalg.norm(centers[:, None, :]-pts, axis=2)
    votes = (abs(dist-radius[:, None]) < 1.25).sum(axis=1)
    k = int(np.argmax(votes))
    if votes[k] < 10:
        return planets, balls
    center = centers[k]
    planets = np.vstack([planets, [*center, radius[k]]])
    balls = [p for p in balls if np.linalg.norm(p-center) > radius[k]+2]
    extra = pts[dist[k] > radius[k]+1.7]
    if len(extra) >= 12 and not balls:
        balls.append(extra.mean(axis=0))
    return planets, balls


class Agent(GravityBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.routes = {}

    def step(self, obs, tools):
        info = obs.info or {}
        description = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("planet" in description and "gravity" in description
                and all(k in controls for k in ("ball", "aim", "release", "mouse"))):
            return super().step(obs, tools)
        frame = obs.frame
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        last = obs.last_action or {}
        if last.get("dropped") or last.get("notice") or last.get("ok") is False:
            return self.release(frame, "input")
        if frame < self.until_frame:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        scene = golf_view(im) if im is not None else None
        if scene is None:
            return self.release(frame, "lost")
        planets, balls, dots, marker, bounds = scene
        if self.plan is not None:
            return self.preview(obs, dots, bounds, im.shape)
        planets, balls = recover_target(im, planets, balls, marker)
        if not balls or marker is None or not len(planets):
            self.golf_prev = None
            return Action("skip", {}, {"event": "unclear", "balls": len(balls)})
        if len(balls) > 1:
            near = [p for p in balls if min(abs(np.linalg.norm(planets[:, :2]-p, axis=1)
                                               -planets[:, 2]-5)) < 3]
            if len(near) == 1:
                balls = near
        if len(balls) != 1:
            self.golf_prev = None
            return Action("skip", {}, {"event": "ambiguous"})
        ball = balls[0]
        stable = self.golf_prev is not None and np.linalg.norm(ball-self.golf_prev) < .25
        self.golf_prev = ball
        if not stable:
            return Action("skip")
        centers = planets[:, :2]
        gap = np.linalg.norm(centers-ball, axis=1)-planets[:, 2]
        i = gap.argmin()
        j = np.argmin(abs(np.linalg.norm(centers-marker, axis=1)-planets[:, 2]))
        if gap[i] > 10:
            return Action("skip")
        # If the route crosses another planet, land there first. Judge
        # obstruction from the launch point, not the source planet center.
        if i != j:
            path = centers[j]-ball
            length = np.linalg.norm(path)
            if length < 1:
                return Action("skip")
            axis = path/length
            along = (centers-ball)@axis
            offset = np.abs((centers-ball)@np.array([-axis[1], axis[0]]))
            blockers = [k for k in range(len(planets)) if k not in (i, j)
                        and 0 < along[k] < length and offset[k] < planets[k, 2]+7]
            if blockers:
                j = min(blockers, key=lambda k: along[k])
        normal = ball-centers[i]
        dest = marker if i == j else centers[j]
        direction = dest-centers[i]
        if min(np.linalg.norm(normal), np.linalg.norm(direction), np.linalg.norm(dest-ball)) < 1:
            return Action("skip")
        normal /= np.linalg.norm(normal)
        tangent = np.array([-normal[1], normal[0]])
        direction /= np.linalg.norm(direction)
        angle = np.arctan2(tangent@direction, normal@direction)
        self.golf_prev = None
        meta = dict(ball=ball.tolist(), angle=float(angle), planets=len(planets), same=bool(i == j))
        if i != j and abs(angle) < 1.05:
            # If we return to the same rim, increase launch speed instead
            # of repeatedly aiming at the same screen coordinate.
            route = tuple(np.rint(np.r_[centers[i], dest]/10).astype(int))
            count = self.routes.get(route, 0)
            self.routes[route] = count+1
            length = np.linalg.norm(dest-ball)
            power = min(590., 1.05*length)
            if count:
                power = min(590., max(power, 250.) + 55*(1+(count-1) % 5))
            target = ball+(dest-ball)*(power/length)
            meta.update(attempt=count+1, power=round(float(power), 2))
            self.plan = (ball, dest, planets[j, 2], target, 0)
            self.until_frame = frame+8
            return golf_hold(target, im.shape, dict(meta, event="aim"))
        # Short inward, tangential shots move along the rim toward the marker
        # or around the source planet until the transfer faces open space.
        target = ball-normal*220+tangent*np.clip(angle*320, -130, 130)
        self.until_frame = frame+12
        return golf_hold(target, im.shape, dict(meta, event="roll"), short=True)
