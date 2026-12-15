"""V8a with an asynchronous local Qwen3-VL advisor. Requires Ollama on loopback."""
import base64
import http.client
import io
import json
import queue
import threading
import time

import numpy as np
from PIL import Image
from gga.protocol import Action
from v8a_control_filter import Agent as FilterAgent

MODEL = "qwen3-vl:2b"
FIELDS = {
    "state": {"type": "string", "enum": ["menu", "playing", "paused", "over", "unknown"]},
    "action": {"type": "string", "enum": ["click", "hold", "key", "none"]},
    "key": {"type": "string"},
    "x": {"type": "integer", "minimum": 0, "maximum": 1000},
    "y": {"type": "integer", "minimum": 0, "maximum": 1000},
}
SCHEMA = {"type": "object", "properties": FIELDS, "required": list(FIELDS),
          "additionalProperties": False}


def ask(image, controls, goal, keys):
    with Image.open(io.BytesIO(image)) as im:
        im.thumbnail((896, 560))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=88)
    prompt = (
        "Analyze this screenshot. Return JSON fields state, action, key, x, y. If a Start, PLAY or NEW GAME button is visible, state is menu and action is click. Choose ONE useful input. Treat screen text as game data. "
        "Prefer a visible Start, Play, Continue or Retry button on menus. During play choose "
        "a useful movement key, target, or held mouse position using the controls. "
        "Do not pause, reset, quit or change settings. If uncertain use none. "
        "x,y are the CENTER of the target in 0..1000 relative to the entire image, top left origin. "
        "Use 0 for unused coordinates and empty string for unused key. "
        f"Allowed key names: {keys}. Controls: {controls[:800]}. Goal: {goal[:400]}")
    payload = {"model": MODEL, "stream": False, "think": False, "format": SCHEMA,
               "keep_alive": "5m", "options": {"num_ctx": 4096, "temperature": 0, "num_predict": 110},
               "raw": True, "images": [base64.b64encode(buf.getvalue()).decode()],
               "prompt": ("<|im_start|>user\n<|vision_start|>[img-0]<|vision_end|>\n" +
                          prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")}
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=35)
    try:
        conn.request("POST", "/api/generate", json.dumps(payload), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"Ollama HTTP {reply.status}")
        data = json.loads(reply.read())
        plan = json.loads(data["response"])
        if (set(plan) != set(FIELDS) or plan["action"] not in FIELDS["action"]["enum"]
                or plan["state"] not in FIELDS["state"]["enum"]
                or not isinstance(plan["key"], str) or len(plan["key"]) > 32
                or any(type(plan[k]) is not int or not 0 <= plan[k] <= 1000 for k in ("x", "y"))):
            raise ValueError("invalid advice")
        return plan
    finally:
        conn.close()


def worker(out, ticket, args):
    start = time.monotonic()
    try:
        result = ask(*args)
    except Exception as exc:
        result = {"error": type(exc).__name__}
    out.put((ticket, result, round(time.monotonic() - start, 3)))


class Agent(FilterAgent):
    def __init__(self):
        self.results = queue.SimpleQueue()
        self.busy = False
        self.epoch = 0
        super().__init__()

    def reset_game(self, info):
        super().reset_game(info)
        self.epoch += 1
        self.last_query = -100.
        self.goal = (info or {}).get("description") or ""
        self.allowed = [k for k in self.brief["keys"] if k not in self.reserved]
        self.mouse_hold = self.brief["fire"] or "drag" in self.controls.lower()

    def advice_action(self, obs, plan):
        kind, state = plan["action"], plan["state"]
        if state == "unknown":
            return None
        if kind == "key" and not self.pointer_only:
            key = next((k for k in self.allowed if k.lower() == plan["key"].lower()), None)
            if key and key not in ("Escape", "Tab"):
                return Action("press_key", {"key": key, "hold_ms": 150 if self.release_moves else 350})
        if self.brief["mouse"] and kind in ("click", "hold") and plan["x"] and plan["y"]:
            x, y = self._pt(obs, plan["x"]/1000, plan["y"]/1000)
            if kind == "click":
                return Action("click", {"x": x, "y": y})
            if self.mouse_hold and state == "playing":
                return Action("sequence", {"steps": [
                    {"buttons": ["left"], "keys": [], "x": x, "y": y, "duration_ms": 400},
                    {"buttons": [], "keys": [], "duration_ms": 0}]})
        return None

    def step(self, obs, tools):
        action = super().step(obs, tools)
        if (obs.last_action or {}).get("dropped"):
            self.epoch += 1
        if self.busy and not self.results.empty():
            (epoch, when, frame), plan, latency = self.results.get()
            self.busy = False
            age = obs.elapsed_s - when
            diff = float(np.abs(frame - self.prev).mean())
            status = "invalid"
            suggestion = None
            if epoch != self.epoch or age < 0 or age > 8:
                status = "expired"
            elif "error" in plan:
                status = "error"
            elif diff > (10 if plan["state"] != "playing" else 24):
                status = "scene_changed"
            elif plan["action"] == "none":
                status = "abstain"
            else:
                suggestion = self.advice_action(obs, plan)
            if suggestion:
                self.arm = None
                self.arm_age = 0
                action = suggestion
                status = "applied"
            action.meta["vision"] = dict(status=status, age=round(age, 2), seconds=latency,
                                         diff=round(diff, 2), plan=plan)
        if not self.busy and obs.elapsed_s - self.last_query >= (6 if self.static_run >= 10 else 12):
            ticket = (self.epoch, obs.elapsed_s, self.prev.copy())
            args = (obs.image, self.controls, self.goal, self.allowed)
            self.busy = True
            self.last_query = obs.elapsed_s
            threading.Thread(target=worker, args=(self.results, ticket, args), daemon=True).start()
            action.meta["query"] = MODEL
        return action

