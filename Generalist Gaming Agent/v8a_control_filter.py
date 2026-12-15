"""Filter v6's gameplay actions using only the control brief."""
import re

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import parse_brief
from v6_control_semantics import Agent as BaseAgent


def control_roles(text):
    roles = {}
    key = r"(Escape|Esc|Enter|Space|[a-z0-9])"
    role = r"(paus\w*|reset\w*|restart\w*|mut\w*|quit\w*|resum\w*)"
    for match in re.finditer(r"\b" + key + r"\s*(?:[:=-]\s*|to\s+)?" + role + r"\b", text, re.I):
        name, purpose = match.groups()
        roles[{"esc": "Escape", "escape": "Escape", "enter": "Enter",
               "space": "Space"}.get(name.lower(), name.lower())] = purpose.lower()
    return roles


class Agent(BaseAgent):
    def reset_game(self, info):
        super().reset_game(info)
        self.controls = (info or {}).get("controls") or ""
        self.reserved = control_roles(self.controls)
        self.pointer_only = bool(re.search(
            r"no keyboard|mouse (?:or touch )?only|pointer only", self.controls, re.I))
        parsed = parse_brief(self.controls)
        if parsed["mouse"] and not parsed["keys"] and not re.search(
                r"keyboard|arrow|keys?\b", self.controls, re.I):
            self.pointer_only = True
        if self.pointer_only:
            self.brief.update(keys=[], mouse=True)
        elif parsed["keys"]:
            self.brief["keys"] = [k for k in parsed["keys"] if k not in self.reserved]
        if self.hold_key in self.reserved or self.pointer_only:
            self.hold_key = None
        self.arms = [a for a in self._build_arms() if self.permitted(a)]
        self.filter_info = {"reserved": sorted(self.reserved), "pointer_only": self.pointer_only,
                            "arms": len(self.arms)}

    def permitted(self, arm):
        if arm[0] in ("keys", "firekey"):
            keys = arm[1] if arm[0] == "keys" else [arm[1][2]]
            return not self.pointer_only and not any(k in self.reserved for k in keys)
        return True

    def _opener(self, obs, gray):
        # Only allow a brief-designated reset after sustained stillness.
        if self.static_run >= 60 and self.static_run % 60 == 0 and not self.pointer_only:
            for key, role in self.reserved.items():
                if role.startswith(("reset", "restart")):
                    return Action("press_key", {"key": key, "hold_ms": 120},
                                  {"recovery": "stalled_reset"})
        for _ in range(8):
            action = super()._opener(obs, gray)
            keys = [k for step in action.params.get("steps", []) for k in step.get("keys", [])]
            if "key" in action.params:
                keys.append(action.params["key"])
            if not keys or (not self.pointer_only and not any(k in self.reserved for k in keys)):
                return action
        return Action("skip")

    def step(self, obs, tools):
        action = super().step(obs, tools)
        if self.t == 1:
            action.meta["filter"] = self.filter_info
        return action

