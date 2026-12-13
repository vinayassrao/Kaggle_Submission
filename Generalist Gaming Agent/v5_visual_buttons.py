"""Locate solid, text-bearing menu buttons directly in the observation pixels."""
import io
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import Explorer


def button_centres(jpeg):
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = image.size
    small = image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.int32)
    bins = rgb // 32
    labels = (bins[:, :, 0] * 8 + bins[:, :, 1]) * 8 + bins[:, :, 2]
    counts = np.bincount(labels.ravel(), minlength=512)
    buttons = []
    for colour in np.argsort(counts)[-24:]:
        if counts[colour] < 40:
            continue
        components, _ = ndimage.label(labels == colour)
        for i, box in enumerate(ndimage.find_objects(components), 1):
            if box is None:
                continue
            ys, xs = box
            bh, bw = ys.stop - ys.start, xs.stop - xs.start
            if not (7 <= bh <= h * .08 and 1.3 * bh <= bw <= 14 * bh and bw <= w * .28):
                continue
            mask = components[box] == i
            if mask.mean() < .50:
                continue
            # Button text interrupts an otherwise contiguous fill in its middle.
            center = mask[bh//4:bh-bh//4, bw//6:bw-bw//6]
            ink = 1 - center.mean()
            if .03 <= ink <= .65:
                x = int((xs.start + bw/2) * w / small.width)
                y = int((ys.start + bh/2) * h / small.height)
                buttons.append((bw * bh * mask.mean(), x, y))
    return [(x, y) for _, x, y in sorted(buttons, reverse=True)]


class Agent(Explorer):
    def reset_game(self, info):
        super().reset_game(info)
        controls = (info or {}).get("controls", "").lower()
        self.click_start = bool(re.search(r"click\s+(?:the\s+)?(?:start|play|new game)\b", controls))
        self.attempted = set()

    def _opener(self, obs, gray):
        if self.click_start:
            for x, y in button_centres(obs.image):
                region = (x // 12, y // 12)
                if region not in self.attempted:
                    self.attempted.add(region)
                    return Action("click", {"x": x, "y": y}, {"recovery": "visual_button"})
        return super()._opener(obs, gray)
