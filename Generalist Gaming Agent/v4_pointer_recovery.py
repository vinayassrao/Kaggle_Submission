"""Explore visible click targets during recovery in explicitly pointer-only games."""
import re

import numpy as np

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import Explorer, blobs


class Agent(Explorer):
    def reset_game(self, info):
        super().reset_game(info)
        controls = (info or {}).get("controls", "").lower()
        self.pointer_only = bool(re.search(
            r"\b(?:mouse(?: or touch)? only|no keyboard|mouse or touch\s*:)", controls))
        self.scenes = []

    def _opener(self, obs, gray):
        if not self.pointer_only:
            return super()._opener(obs, gray)

        # Revisit the next target when a click leaves the same layout visible.
        # Block averages make the comparison less sensitive to cursor movement.
        signature = gray.reshape(10, 6, 16, 6).mean(axis=(1, 3))
        for previous, visits in self.scenes:
            if np.abs(previous - signature).mean() < 3:
                break
        else:
            visits = {}
            self.scenes.append((signature, visits))
            if len(self.scenes) > 32:
                self.scenes.pop(0)

        targets = blobs(gray, limit=20) + [(0.5, 0.5)]
        targets.extend(((x + 0.5) / 8, (y + 0.5) / 6) for y in range(6) for x in range(8))
        def region(point):
            return (int(point[0] * 32), int(point[1] * 24))

        point = min(targets, key=lambda p: visits.get(region(p), 0))
        cell = region(point)
        visits[cell] = visits.get(cell, 0) + 1
        x, y = self._pt(obs, *point)
        return Action("click", {"x": x, "y": y}, {"recovery": "pointer", "layout_count": len(self.scenes)})
