"""V6 with control-brief parsing for exclusions and keys with multiple roles."""
import re

from gga.protocol import Action
from gga_eval.agents.external.cpu_explorer import parse_brief
from v6_control_semantics import Agent as ControlBase


def interpret_controls(text, fallback):
    if not text.strip():
        return fallback, set(), [], False, False
    low = text.lower()
    no_mouse = bool(re.search(r"\b(?:no (?:mouse|pointer)(?: input| control)?|keyboard only)\b"
                              r"|\bmouse (?:does nothing|is disabled)\b", low))
    no_keys = bool(re.search(r"\b(?:no keyboard|mouse (?:or touch )?only|pointer only)\b", low))
    cleaned = re.sub(r"\b(?:the )?(?:arrow keys?|arrows|wasd) (?:do(?:es)? nothing|"
                     r"(?:are|is) disabled|(?:do|does) not work)\b", "", text, flags=re.I)
    cleaned = re.sub(r"\bno (?:arrow keys?|arrows|wasd)\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:player|level|stage|team)\s*#?\d+\b|\b\d+(?:\.\d+)?[ -]*"
                     r"(?:ms|s|seconds?|minutes?|points?|times?|frames?|percent)\b|\d+%", "",
                     cleaned, flags=re.I)
    parsed = parse_brief(cleaned)
    parsed["mouse"] = not no_mouse and (parsed["mouse"] or no_keys)
    keys = parsed["keys"]
    if re.search(r"\b(?:Press A\b|A (?:turns|moves|steers|rotates|jumps)\b)", cleaned) and "a" not in keys:
        keys.append("a")
    # Distinguish a key command from e.g. a countdown or a numbered player.
    digits = set()
    for m in re.finditer(r"\b(?:keys?|press|use|hold|digits?)\s+([0-9])(?:\s*[-–]\s*([0-9]))?\b", cleaned, re.I):
        digits.update(str(i) for i in range(int(m[1]), int(m[2] or m[1])+1))
    keys = [k for k in keys if not k.isdigit() or k in digits]
    reserved, starts = set(), []
    for k in keys:
        token = r"\b" + (r"esc(?:ape)?" if k == "Escape" else re.escape(k.lower())) + r"\b"
        if re.search(token + r"\s*(?:[:=-]\s*|to\s+)?(?:paus|reset|restart|mut|quit)\w*\b", low):
            reserved.add(k)
        if re.search(token + r"(?: on the title screen)?\s+(?:to )?(?:start|play|begin|jump|move|confirm|attack)\w*\b", low):
            starts.append(k)
    # A title can animate indefinitely, so keep dual-use keys in normal exploration too.
    reserved.difference_update(starts)
    parsed["keys"] = [] if no_keys else [k for k in keys if k not in reserved]
    pointer = no_keys or (parsed["mouse"] and not keys and not re.search(r"\b(?:keyboard|key|keys)\b", low))
    return parsed, reserved, starts, pointer, no_mouse


class Agent(ControlBase):
    def reset_game(self, info):
        super().reset_game(info)
        text = (info or {}).get("controls") or ""
        self.brief, self.reserved, self.starts, self.pointer, self.no_mouse = interpret_controls(text, self.brief)
        if self.pointer or self.hold_key in self.reserved:
            self.hold_key = None
        if self.no_mouse:
            self.click_start = False
        self.arms = [arm for arm in self._build_arms() if self._allowed(arm)]

    def _allowed(self, arm):
        if arm[0] == "keys":
            return not self.pointer and not self.reserved.intersection(arm[1])
        if arm[0] == "firekey":
            return not self.pointer and arm[1][2] not in self.reserved
        return True

    def _opener(self, obs, gray):
        if self.no_mouse and self.starts and (self.t == 1 or self.static_run % 9 == 0):
            return Action("press_key", {"key": self.starts[0], "hold_ms": 120},
                          {"recovery": "brief_start"})
        for _ in range(8):
            action = super()._opener(obs, gray)
            steps = action.params.get("steps", [])
            if self.no_mouse and (action.tool == "click" or any(s.get("buttons") for s in steps)):
                continue
            keys = [k for step in steps for k in step.get("keys", [])]
            if "key" in action.params:
                keys.append(action.params["key"])
            if not keys or (not self.pointer and not self.reserved.intersection(keys)):
                return action
        return Action("skip")

    def step(self, obs, tools):
        action = super().step(obs, tools)
        if self.t == 1:
            action.meta["controls"] = dict(keys=self.brief["keys"], reserved=sorted(self.reserved),
                                           starts=self.starts, pointer_only=self.pointer,
                                           mouse_disabled=self.no_mouse)
        return action
