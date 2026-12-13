"""Try centres of visible text lines when an explicitly named menu action stalls."""
import io
import re

import cv2
import numpy as np
from PIL import Image

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import Explorer


def text_targets(jpeg):
    gray = np.asarray(Image.open(io.BytesIO(jpeg)).convert("L"))
    edges = cv2.Canny(gray, 45, 120)
    targets = []
    for span in (7, 13):
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, span), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (8 <= h <= 56 and 1.4*h <= w <= 16*h):
                continue
            density = np.count_nonzero(edges[y:y+h, x:x+w]) / (w*h)
            if .09 <= density <= .60:
                targets.append((abs(density-.25), x+w//2, y+h//2))
    return [(x,y) for _,x,y in sorted(targets)]


class Agent(Explorer):
    def reset_game(self, info):
        super().reset_game(info)
        controls = (info or {}).get("controls", "").lower()
        self.click_start = bool(re.search(r"click\s+(?:the\s+)?(?:start|play|new game)\b", controls))
        self.attempted = set()

    def _opener(self, obs, gray):
        if self.click_start and self.static_run >= 24:
            for x, y in text_targets(obs.image):
                region = (x//10, y//10)
                if region not in self.attempted:
                    self.attempted.add(region)
                    return Action("click", {"x": x, "y": y}, {"recovery": "text_target"})
        return super()._opener(obs, gray)
