"""Verify rest at simulation rate before committing a gravity golf shot."""
import cv2
import numpy as np
from gga.protocol import Action
from v13e_rim_search import Agent as SearchBase, golf_view, golf_hold


def still_at_contact(obs, ball):
    """Check intermediate images too. A bouncing ball can revisit a position."""
    frames = getattr(obs, "frames", None) or []
    if len(frames) < 2:
        return True
    # Fast path for the usual static sky. Ignore changes outside the ball
    # neighbourhood if a HUD or other animation updates between frames.
    if all(frame == obs.image for _, frame in frames):
        return True
    x, y = np.rint(ball).astype(int)
    def patch(data):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        return image[max(0, y-12):y+13, max(0, x-12):x+13]

    current = patch(obs.image)
    if current is None or not current.size:
        return False
    for _, frame in frames:
        if frame == obs.image:
            continue
        prev = patch(frame)
        if prev is None or prev.shape != current.shape:
            return False
        if np.count_nonzero(cv2.absdiff(current, prev) > 30) >= 3:
            return False
    return True


class Agent(SearchBase):
    def step(self, obs, tools):
        action = super().step(obs, tools)
        meta = action.meta
        if meta.get("event") not in ("aim", "roll") or "ball" not in meta:
            return action
        ball = np.array(meta["ball"])
        if not still_at_contact(obs, ball):
            self.plan = None
            self.golf_prev = ball
            self.until_frame = obs.frame + 4
            if meta.get("same"):
                self.shots = max(0, self.shots-1)
            return Action("skip", {}, {"event": "moving", "ball": meta["ball"]})
        if not meta.get("same") or self.shots < 3:
            return action
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        planets, _, _, marker, bounds = golf_view(im)
        if marker is None or not len(planets):
            return action
        planet = planets[np.argmin(abs(np.linalg.norm(planets[:, :2]-marker, axis=1)-planets[:, 2]))]
        if planet[2] >= 18 or np.linalg.norm(ball-planet[:2]) < 1:
            return action
        # On a small rim the usual inward stroke barely advances. Rotate
        # the launch toward the tangent, reducing power near the goal.
        normal = ball-planet[:2]
        normal /= np.linalg.norm(normal)
        tangent = np.array([-normal[1], normal[0]])*np.sign(meta["angle"])
        inward, lateral = [(35, 128), (15, 153), (65, 170), (5, 115),
                           (80, 200), (50, 95)][((self.shots-3)//3) % 6]
        if abs(meta["angle"]) < .65:
            lateral = 75
        x, y, w, h = bounds
        target = np.clip(ball-inward*normal+lateral*tangent, [x+3, y+3], [x+w-4, y+h-4])
        meta.pop("scale", None)
        meta.pop("clipped", None)
        meta.update(small_rim=True, inward=inward, lateral=lateral)
        return golf_hold(target, im.shape, meta, short=True)
