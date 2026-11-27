"""Calibration agents: one fixed input policy, chosen by the environment variable GGA_POLICY.

  hold_right   hold ArrowRight          hold_space   hold Space
  click_center click the centre         fire_center  hold the left button at the centre
  alt_lr       alternate ArrowLeft / ArrowRight every 0.6 s

Each game starts with an opener (click the centre, Space, Enter, one per decision for 3 s), and the
opener cycle repeats whenever the screen has been nearly still for 3 s (a menu or a death screen),
so a policy that needs the game started gets it started. No game-specific code."""
import io
import os

import numpy as np
from PIL import Image

from gga.protocol import Action

OPENER = ("click", "Space", "Enter")


def _gray(jpeg):
    im = Image.open(io.BytesIO(jpeg))
    im.draft("L", (192, 120))
    return np.asarray(im.convert("L").resize((48, 30)), dtype=np.float32)


class Agent:
    def __init__(self):
        self.policy = os.environ.get("GGA_POLICY", "hold_right")
        self.last_t = float("inf")

    def _new_game(self):
        self.prev, self.still, self.opener_i = None, 0, 0

    def _opener(self, obs):
        kind = OPENER[self.opener_i % len(OPENER)]
        self.opener_i += 1
        if kind == "click":
            return Action("click", {"x": obs.info["width"] // 2, "y": obs.info["height"] // 2})
        return Action("press_key", {"key": kind, "hold_ms": 100})

    def step(self, obs, tools):
        if obs.elapsed_s < self.last_t or (obs.elapsed_s == self.last_t and not obs.last_action):
            self._new_game()
        self.last_t = obs.elapsed_s
        g = _gray(obs.image)
        diff = 0.0 if self.prev is None else float(np.abs(g - self.prev).mean())
        self.prev = g
        self.still = self.still + 1 if diff < 0.3 else 0
        if obs.elapsed_s < 3.0 or self.still >= 15:
            if self.still >= 15:
                self.still = 12          # try an opener every 3 decisions while still
            return self._opener(obs)
        w, h = obs.info["width"], obs.info["height"]
        p = self.policy
        if p == "hold_right":
            return Action("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_ms": 0}]})
        if p == "hold_space":
            return Action("sequence", {"steps": [{"keys": ["Space"], "duration_ms": 0}]})
        if p == "click_center":
            return Action("click", {"x": w // 2, "y": h // 2})
        if p == "fire_center":
            return Action("sequence", {"steps": [{"buttons": ["left"], "x": w // 2, "y": h // 2, "duration_ms": 0}]})
        if p == "alt_lr":
            key = "ArrowLeft" if int(obs.elapsed_s / 0.6) % 2 else "ArrowRight"
            return Action("sequence", {"steps": [{"keys": [key], "duration_ms": 0}]})
        raise ValueError(f"unknown GGA_POLICY {p!r}")
