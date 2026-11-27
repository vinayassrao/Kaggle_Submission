"""Random agent: a smoke test of the action space (keys, clicks, moves, holds, sequences).

Seeded, so two runs send the same choices (timing can still differ)."""
import os
import random

from gga.protocol import Action

KEYS = ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space", "Enter",
        "w", "a", "s", "d", "q", "e", "r"]


class Agent:
    def __init__(self):
        self.rng = random.Random(0)
        self.dump = os.environ.get("GGA_DUMP_DIR")   # optional: save a frame every 10 s of game time
        self.next_dump = 0.0

    def step(self, obs, tools):
        if self.dump and obs.elapsed_s >= self.next_dump:
            os.makedirs(self.dump, exist_ok=True)
            with open(os.path.join(self.dump, f"t{int(obs.elapsed_s):03d}.jpg"), "wb") as f:
                f.write(obs.image)
            self.next_dump = obs.elapsed_s + 10
        if obs.elapsed_s < self.next_dump - 20:     # a new game started
            self.next_dump = 0.0
        r, w, h = self.rng, obs.info["width"], obs.info["height"]
        kind = r.random()
        if kind < 0.35:
            return Action("press_key", {"key": r.choice(KEYS), "hold_ms": r.choice([100, 300, 600])})
        if kind < 0.6:
            return Action("click", {"x": r.randrange(w), "y": r.randrange(h)})
        if kind < 0.75:
            return Action("move", {"x": r.randrange(w), "y": r.randrange(h)})
        if kind < 0.9:
            return Action("hold_keys", {"keys": r.sample(KEYS[:4], 2), "duration_ms": 400})
        steps = [{"keys": [r.choice(KEYS[:4])], "duration_ms": 200} for _ in range(5)]
        steps.append({"keys": [], "duration_ms": 0})
        return Action("sequence", {"steps": steps})
