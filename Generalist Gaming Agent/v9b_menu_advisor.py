"""V6 with a local, asynchronous menu reader. Requires Ollama qwen3-vl:2b."""
import base64
import http.client
import io
import json
import queue
import re
import threading
import time

import numpy as np
from PIL import Image
from gga.protocol import Action
from v6_control_semantics import Agent as Base

MODEL = "qwen3-vl:2b"


def candidates(text):
    low = text.lower()
    choices = []
    for key in ("Space", "Enter"):
        if re.search(r"\b" + key.lower() + r"\b[^.;]{0,42}\b(?:start|begin|play)\b", low):
            choices.append(("key", key))
    if re.search(r"\b(?:click|tap)\b", low) and not re.search(r"\bno mouse\b", low):
        for label in ("easy", "start game", "new game", "play", "start", "begin"):
            if re.search(r"\b" + label + r"\b", low):
                choices.append(("click", label))
        if re.search(r"restart|replay|new game|play again", low):
            choices.append(("over", "play again"))
    return choices


def read_image(im, prompt, schema=None):
    buf = io.BytesIO()
    im.thumbnail((896, 560))
    im.convert("RGB").save(buf, "JPEG", quality=88)
    body = dict(model=MODEL, raw=True, stream=False, keep_alive="3m",
                images=[base64.b64encode(buf.getvalue()).decode()],
                options=dict(num_ctx=4096, num_predict=96, temperature=0),
                prompt="<|im_start|>user\n<|vision_start|>[img-0]<|vision_end|>\n" +
                prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if schema:
        body["format"] = schema
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=25)
    try:
        conn.request("POST", "/api/generate", json.dumps(body), {"Content-Type": "application/json"})
        rsp = conn.getresponse()
        if rsp.status != 200:
            raise RuntimeError("vision service unavailable")
        return json.loads(rsp.read())["response"].strip()
    finally:
        conn.close()


def choose(image, choices):
    if not choices:
        return {"status": "no_menu_controls"}
    im = Image.open(io.BytesIO(image))
    w, h = im.size
    transcript = read_image(im.copy(), "Transcribe the visible controls and instructions exactly. "
                            "Only include text shown. One control per line. Do not suggest actions.")
    words = " ".join(re.findall("[a-z]+", transcript.lower()))
    for rank, (kind, label) in enumerate(choices, 1):
        if kind == "key":
            if re.search(r"\b" + label.lower() + r"\b.{0,25}\b(play|start|begin)\b", words):
                return {"status": "candidate", "key": label, "choice": rank}
        elif re.search(r"\b" + label + r"\b", words):
            if kind == "over" and not re.search(r"\b(game over|distance|score|you died)\b", words):
                continue
            break
    else:
        return {"status": "abstain"}
    fields = {"x": {"type": "integer"}, "y": {"type": "integer"}}
    schema = {"type": "object", "properties": fields, "required": list(fields),
              "additionalProperties": False}
    prompt = (f"Locate the center of the button labelled '{label}'. Give x and y in 0..1000 "
              "relative to the whole screenshot from the top left. If absent give zeros.")
    result = json.loads(read_image(im.copy(), prompt, schema))
    if not all(type(result[k]) is int and 0 < result[k] < 1000 for k in ("x", "y")):
        return {"status": "bad_point"}
    x, y = round(w*result["x"]/1000), round(h*result["y"]/1000)
    crop = im.crop((x-w//8, y-h//22, x+w//8, y+h//22))
    transcript = read_image(crop.resize((640, 144)), "Read the button text exactly. Output only its text, or NONE.")
    words = " ".join(re.findall("[a-z]+", transcript.lower()))
    ok = words == label or (label == "start" and words == "start game")
    return dict(status="candidate" if ok else "unverified", label=label, choice=rank, x=x, y=y,
                observed=words[:40])


def consult(out, ticket, image, choices):
    start = time.monotonic()
    try:
        plan = choose(image, choices)
    except Exception as exc:
        plan = dict(status="error", error=type(exc).__name__)
    out.put((ticket, plan, round(time.monotonic()-start, 3)))


class Agent(Base):
    def __init__(self):
        self.out = queue.SimpleQueue()
        self.busy = False
        self.epoch = 0
        super().__init__()

    def reset_game(self, info):
        super().reset_game(info)
        self.epoch += 1
        self.options = candidates((info or {}).get("controls") or "")
        self.last_query = -100.
        self.check = None
        self.blocked = None

    def step(self, obs, tools):
        action = super().step(obs, tools)
        now = obs.elapsed_s
        if (obs.last_action or {}).get("dropped"):
            self.epoch += 1
            self.check = self.blocked = None
        if self.blocked is not None and np.abs(self.prev-self.blocked).mean() > 12:
            self.blocked = None
        if self.check is not None and now >= self.check[0]:
            change = float(np.abs(self.prev-self.check[1]).mean())
            action.meta["after_menu_diff"] = round(change, 3)
            self.check = None
        if self.busy and not self.out.empty():
            (epoch, sent, frame), plan, latency = self.out.get()
            self.busy = False
            age = now-sent
            diff = float(np.abs(frame-self.prev).mean())
            if epoch != self.epoch or not 0 <= age <= 8:
                plan["status"] = "stale"
            elif plan["status"] == "candidate":
                if diff > 8:
                    plan["status"] = "changed"
                elif self.blocked is not None:
                    plan["status"] = "repeat"
                else:
                    original = {"tool": action.tool, "params": action.params}
                    if "key" in plan:
                        action = Action("press_key", {"key": plan["key"], "hold_ms": 150})
                    else:
                        action = Action("click", {"x": plan["x"], "y": plan["y"]})
                    self.arm, self.arm_age = None, 0
                    self.blocked = self.prev
                    self.check = now+1., self.prev
                    plan.update(status="applied", displaced=original)
            action.meta["vision"] = dict(plan, age=round(age, 2), seconds=latency, diff=round(diff, 2))
        if (self.options and not self.busy and self.blocked is None and
                (self.t == 1 or (self.static_run >= 8 and now-self.last_query >= 12))):
            self.busy = True
            self.last_query = now
            ticket = self.epoch, now, self.prev.copy()
            threading.Thread(target=consult, args=(self.out, ticket, obs.image, self.options),
                             daemon=True).start()
            action.meta["vision_query"] = MODEL
        return action
