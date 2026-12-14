"""Choose recovery actions from the input semantics in the controls brief."""
import re

from gga.protocol import Action
from v5b_text_buttons import Agent as VisualExplorer


class Agent(VisualExplorer):
    def reset_game(self, info):
        super().reset_game(info)
        controls = (info or {}).get("controls", "").lower()
        self.click_start |= bool(re.search(
            r"\bclick\b[^.;!?]{0,40}\b(?:start|play|new game)\b", controls))
        hold = re.search(r"\bhold(?: down)?\s+(?:the\s+)?([a-z0-9]|space|shift)\b", controls)
        self.hold_key = next((k for k in self.brief["keys"]
                              if hold and k.lower() == hold[1]), None)
        self.release_moves = bool(re.search(
            r"\b(?:keyup|key release|press.and.release)\b", controls))

    def _opener(self, obs, gray):
        if self.hold_key and self.static_run >= 27 and self.static_run % 9 == 0:
            return Action("press_key", {"key": self.hold_key, "hold_ms": 500},
                          {"recovery": "explicit_hold"})
        return super()._opener(obs, gray)

    def _act(self, obs, arm):
        # End each movement explicitly so consecutive choices of the same
        # key still produce distinct keyup events in turn-based games.
        if self.release_moves and arm[0] == "keys":
            return Action("sequence", {"steps": [
                {"keys": list(arm[1]), "duration_ms": 150},
                {"keys": [], "duration_ms": 0},
            ]}, {"movement": "release"})
        return super()._act(obs, arm)
