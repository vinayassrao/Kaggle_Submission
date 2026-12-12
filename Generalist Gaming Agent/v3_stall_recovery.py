"""Original explorer with delayed, brief-directed recovery after a sustained stall."""
import re

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import Explorer


class Agent(Explorer):
    def reset_game(self, info):
        super().reset_game(info)
        controls = (info or {}).get("controls", "")
        self.probe_keys = [key for key in self.brief["keys"]
                           if key not in {"Escape", "Enter", "Tab"}]
        # An explicit hold is a stronger first probe than a short tap.
        match = re.search(r"\bhold(?: down)?\s+(?:the\s+)?([a-z0-9]|space|shift)\b",
                          controls, re.IGNORECASE)
        self.hold_key = None
        if match:
            self.hold_key = next((key for key in self.probe_keys
                                  if key.lower() == match[1].lower()), None)
        if self.hold_key:
            self.probe_keys.remove(self.hold_key)
            self.probe_keys.insert(0, self.hold_key)
        self.probe_index = 0

    def _opener(self, obs, gray):
        # The base class counts consecutive quiet observations at 5 Hz.
        # Allow a full opener cycle before probing, then probe every 1.8 s.
        if self.static_run >= 27 and self.static_run % 9 == 0 and len(self.probe_keys) > 1:
            key = self.probe_keys[self.probe_index % len(self.probe_keys)]
            self.probe_index += 1
            return Action("press_key", {"key": key, "hold_ms": 500 if key == self.hold_key else 150})
        return super()._opener(obs, gray)
