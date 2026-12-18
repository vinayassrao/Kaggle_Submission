"""V11 with two-player patrols for a shared trampoline."""
import cv2
import numpy as np
from gga.protocol import Action
from v11_road_control import Agent as ExplorerBase


def patrol_view(image):
    im = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    green = im[:, :, 1]
    mask = cv2.dilate((green < 80).astype(np.uint8), np.ones((3, 6), np.uint8))
    boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
    mats = [(int(x), int(w)) for x, y, w, h, _ in boxes
            if w > .45*green.shape[1] and y > .6*len(green) and h < .04*len(green)]
    if not mats:
        return None
    left, width = max(mats, key=lambda pair: pair[1])
    # Use the labels above the players. The other bouncing figures share
    # their colors. Each control set stays in its own half of the mat.
    labels = [float((x+w/2-left)/width) for x, y, w, h, area in boxes
              if 20 <= w <= 23 and 13 <= h <= 15 and area >= 215]
    return [min((u if side == 0 else 1-u for u in labels
                 if (u < .5) == (side == 0)), default=None) for side in range(2)]


class Agent(ExplorerBase):
    def step(self, obs, tools):
        brief = obs.info or {}
        controls = brief.get("controls", "").lower()
        if not ("wasd" in controls and "arrow" in controls and "player 2" in controls
                and "trampoline" in brief.get("description", "").lower()):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(brief)
            self.inward = [False, False]
            self.absent = 0
        self.last_elapsed = obs.elapsed_s
        positions = patrol_view(obs.image)
        if positions is None:
            return Action("wait", {"duration_ms": 100, "release_inputs": True})
        self.absent = self.absent+1 if positions == [None, None] else 0
        if self.absent > 10:
            self.absent = 0
            return Action("press_key", {"key": "Escape", "hold_ms": 100})
        # Reverse early enough to brake before a fall. Release if a future
        # decision is delayed so a held key cannot drive a player off.
        keys = []
        for i, pos in enumerate(positions):
            if pos is not None:
                if pos < .065:
                    self.inward[i] = True
                elif pos > .42:
                    self.inward[i] = False
            inward = self.inward[i] if pos is not None else True
            keys.append((("a", "d"), ("ArrowRight", "ArrowLeft"))[i][int(inward)])
        return Action("sequence", {"steps": [{"keys": keys, "duration_frames": 5},
                                             {"keys": [], "duration_frames": 0}]},
                      {"positions": positions, "keys": keys})
