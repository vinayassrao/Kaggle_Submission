"""V12b plus a screen-only controller for gravity-driven golf."""
import cv2
import numpy as np
from gga.protocol import Action
from v12b_restart import Agent as ExplorerBase


def golf_view(im):
    """Recover the playfield, circular rims, attached ball and trajectory dots."""
    _, green, red = cv2.split(im)
    shapes, _ = cv2.findContours((green < 10).astype('uint8'), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
    if not shapes:
        return None
    x, y, w, h = max(map(cv2.boundingRect, shapes), key=lambda rect: rect[2]*rect[3])
    if w < 120 or h < 100:
        return None
    mask = (green[y:y+h, x:x+w] > 75).astype('uint8')
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    planets, balls, dots = [], [], []
    for i, (l, t, a, c, area) in enumerate(stats[1:], 1):
        if max(a, c) > 25:
            yy, xx = np.where(labels[t:t+c, l:l+a] == i)
            points = np.array([xx+l+x+.5, yy+t+y+.5]).T
            # A ball at rest joins the rim. Refine the circle with inliers,
            # then take the remaining protrusion as the ball position.
            z = points
            for cut in (4, 1.5, 1, .8):
                if len(z) < 6:
                    break
                mat = np.c_[2*z, np.ones(len(z))]
                px, py, k = np.linalg.lstsq(mat, (z*z).sum(axis=1), rcond=None)[0]
                radius = np.sqrt(max(0., k+px*px+py*py))
                dist = np.linalg.norm(points-[px, py], axis=1)
                z = points[abs(dist-radius) < cut]
            else:
                planets.append((px, py, radius))
                extra = points[dist > radius+1.7]
                if len(extra) > 10:
                    balls.append(extra.mean(axis=0))
        elif 7 <= max(a, c) <= 15:
            balls.append(centers[i]+[x+.5, y+.5])
        elif area >= 3:
            dots.append(centers[i]+[x+.5, y+.5])
    v, u = np.where(cv2.subtract(red, green)[y:y+h, x:x+w] > 35)
    marker = np.array([u.mean()+x+.5, v.mean()+y+.5]) if len(u) else None
    return np.array(planets), balls, np.array(dots).reshape(-1, 2), marker, (x, y, w, h)


def golf_hold(target, shape, meta, short=False):
    h, w = shape[:2]
    x, y = np.rint(np.clip(target, [1, 1], [w-1, h-1])).astype(int).tolist()
    steps = [dict(x=x, y=y, buttons=['left'], duration_frames=4 if short else 0)]
    if short:
        steps.append(dict(x=x, y=y, buttons=[], duration_frames=0))
    return Action("sequence", {"steps": steps}, dict(meta, to=[x, y]))

class Agent(ExplorerBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.golf_prev = self.plan = None
        self.until_frame = 0

    def release(self, frame, reason):
        self.plan = self.golf_prev = None
        self.until_frame = frame+12
        return Action('wait', {'duration_ms': 50, 'release_inputs': True},
                      {'event': 'release', 'reason': reason})

    def preview(self, obs, dots, bounds, shape):
        origin, goal, radius, target, tries = self.plan
        x, y, w, h = bounds
        edge = ((dots[:, 0] < x+25) | (dots[:, 0] > x+w-25)
                | (dots[:, 1] < y+25) | (dots[:, 1] > y+h-25))
        if not edge.any() or len(dots) <= 3:
            return self.release(obs.frame, "bounded")
        direction = goal-origin
        length = np.linalg.norm(direction)
        axis = direction/length
        side = np.array([-axis[1], axis[0]])
        along = (dots-origin)@axis
        # Ignore dots after a bounce when measuring the approach angle.
        points = dots[(along > length*.25) & (along < length-radius-6)]
        if not len(points):
            points = dots[(along > length*.25) & (along < length+max(radius+25, 90))]
        error = 0.
        if len(points):
            q = points[np.argmax((points-origin)@axis)]
            error = float((q-goal)@side)
        if tries >= 3:
            target = origin+(target-origin)*.88
        if abs(error) < 2:
            error = 4*(-1)**tries
        if tries >= 8:
            # Cut power instead of sending a predicted out-of-bounds shot.
            self.plan = self.golf_prev = None
            self.until_frame = obs.frame+12
            return golf_hold(origin, shape, {"event": "cancel"}, short=True)
        target = target-side*error*np.linalg.norm(target-origin)/length*.84
        self.plan = (origin, goal, radius, target, tries+1)
        self.until_frame = obs.frame+8
        return golf_hold(target, shape, {"event": "adjust", "error": error})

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
        if len(balls) != 1 or marker is None or not len(planets):
            self.golf_prev = None
            return Action("skip", {}, {"event": "unclear", "balls": len(balls)})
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
            target = ball+(dest-ball)*min(590/np.linalg.norm(dest-ball), 1.05)
            self.plan = (ball, dest, planets[j, 2], target, 0)
            self.until_frame = frame+8
            return golf_hold(target, im.shape, dict(meta, event="aim"))
        # Short inward, tangential shots move along the rim toward the marker
        # or around the source planet until the transfer faces open space.
        target = ball-normal*220+tangent*np.clip(angle*320, -130, 130)
        self.until_frame = frame+12
        return golf_hold(target, im.shape, dict(meta, event="roll"), short=True)
