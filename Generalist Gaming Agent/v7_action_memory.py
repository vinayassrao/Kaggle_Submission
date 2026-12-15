"""Learn temporary, screen-specific action preferences from delayed visual changes."""
import numpy as np
from v6_control_semantics import Agent as ControlAgent


class Agent(ControlAgent):
    def reset_game(self, info):
        super().reset_game(info)
        self.misses = {}
        self.pending = None
        self.avoided = 0
        self.motion = None
        self.last_gray = None

    def _screen(self):
        # Coarse brightness bins tolerate small movements and JPEG artifacts.
        tiles = self.prev.reshape(6, 10, 8, 12).mean(axis=(1, 3))
        return (tiles // 32).astype(np.uint8).tobytes()

    def _credit(self, reward):
        # The inherited step has just decoded this frame into self.prev.
        if self.last_gray is not None:
            change = np.abs(self.prev - self.last_gray)
            self.motion = change if self.motion is None else .85*self.motion + .15*change
        self.last_gray = self.prev
        if self.pending is None:
            return
        start, screen, arm, before, background = self.pending
        if arm != self.arm:
            self.pending = None
            return
        if self.t - start < 2:
            return
        self.pending = None
        delta = np.abs(self.prev - before)
        response = np.maximum(delta - 1.5*background, 0)
        key = (screen, arm)
        # Only label near-identical images as failures. Animation is ambiguous.
        if delta.mean() < .15 and np.count_nonzero(delta > 12) < 5:
            count, last = self.misses.get(key, (0, -100))
            self.misses[key] = (count + 1 if self.t-last < 100 else 1, self.t)
            super()._credit(-.3)
        elif np.count_nonzero(response > 12) >= 5:
            self.misses.pop(key, None)
            super()._credit(min(float(response.mean())/6, 1) + .15)
        else:
            super()._credit(0.)

    def _choose(self):
        screen = self._screen()
        original = self.arms
        eligible = []
        for arm in original:
            count, last = self.misses.get((screen, arm), (0, -100))
            if count < 2 or self.t - last >= 30 or arm[0] == "idle":
                eligible.append(arm)
        self.avoided = len(original) - len(eligible)
        self.arms = eligible if len(eligible) > 1 else original
        try:
            return super()._choose()
        finally:
            self.arms = original

    def _act(self, obs, arm):
        action = super()._act(obs, arm)
        self.pending = (self.t, self._screen(), arm, self.prev,
                        self.motion if self.motion is not None else 0.)
        if self.release_moves and arm[0] == "keys":
            # The keys are already up by the second observation.
            self.arm_age = 2
        if self.avoided:
            action.meta["cooldown_count"] = self.avoided
        return action

    def step(self, obs, tools):
        if (obs.last_action or {}).get("dropped"):
            self.pending = None
        return super().step(obs, tools)
