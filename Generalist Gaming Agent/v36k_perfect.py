"""Cut the user approaches and close the upper corridor on the final map."""
import cv2
import numpy as np
from gga.protocol import Action
from v35d_release import Agent as SurveyBase


def kat_prompt(jpeg):
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if im is None or im.shape != (250, 400):
        return None
    white = im > 165
    # Require a lower prompt and a heading, ignoring brief centered alerts.
    if white[134:186, 104:297].sum() < 100 or white[90:130, 104:297].sum() < 130:
        return None
    # The completion panel has a short centered last line and four rows above.
    line = white[150:161, 104:297]
    return bool(line.sum() > 100 and line[:, :57].sum() < 8
                and white[90:130, 104:297].sum() > 445)


def kat_victory(jpeg):
    """Confirm the end banner and a perfect five-digit score on the HUD."""
    im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None or im.shape != (1000, 1600):
        return False
    # The end banner has different line widths from the per-level dialog.
    for y, left, right in ((415, 576, 1016), (460, 630, 963), (550, 502, 1098)):
        xs = np.flatnonzero((im[y:y+40] > 165).sum(axis=0) > 2)
        if not len(xs) or abs(xs[0] - left) > 5 or abs(xs[-1] - right) > 5:
            return False
    # The dividers indicate a two-digit offline count and a five-digit
    # current score. Match the last three digits and infected count to the
    # visible zero online. Check the thousands digit separately below.
    bars = (im[192:215] > 130).sum(axis=0)
    if any(bars[x-1:x+2].max() < 16 for x in (509, 649, 788, 949)):
        return False
    zero = im[196:213, 407:420]
    matches = cv2.matchTemplate(im[196:213], zero, cv2.TM_CCOEFF_NORMED)[0]
    if not all(matches[x-1:x+2].max() > .85 for x in (664, 900, 911, 922)):
        return False
    # The score cannot exceed 13,000. Require the open left side, three
    # horizontal strokes and both right strokes of the 3 to rule out 10–12k.
    digit = im[198:211, 892:900] > 120
    return bool(digit[3:5, :3].sum() <= 1 and digit[8:11, :3].sum() <= 1
                and all(digit[y:y+2, 2:6].sum() >= 6 for y in (0, 5, 11))
                and digit[2:5, 5:].sum() >= 4 and digit[7:11, 5:].sum() >= 5)


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.kat_since = None
        self.kat_due = self.kat_level = 0
        self.kat_check = self.kat_done = False

    def step(self, obs, tools):
        info = obs.info or {}
        if not ("cut infected users" in info.get("description", "").lower()
                and "teleport" in info.get("controls", "").lower()):
            return super().step(obs, tools)
        t = obs.elapsed_s
        if t <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = t
        if t < self.kat_due:
            return Action("skip")
        if self.kat_done:
            return Action("skip")
        if self.kat_check:
            self.kat_check = False
            if kat_victory(obs.image):
                self.kat_done = True
                return Action("skip", {}, {"event": "perfect_finish"})
        cleared = kat_prompt(obs.image)
        # A transient alert can overwrite the completion prompt permanently.
        # After 12 seconds without a prompt, try the next route once. A loss
        # panel will resynchronize us if the level estimate was wrong.
        recover = cleared is None and self.kat_level > 0 and t >= self.kat_due + 9
        if recover:
            cleared = True
        else:
            if cleared is None:
                self.kat_since = None
                return Action("skip")
            if self.kat_since is None:
                self.kat_since = t
            # Allow the full loss animation to settle before a fresh attempt.
            settle = 2.5 if self.kat_level and not cleared else .85
            if t - self.kat_since < settle:
                return Action("skip")
        self.kat_level = self.kat_level + 1 if cleared and self.kat_level else 1
        self.kat_due, self.kat_since = t + 3, None
        if self.kat_level == 1:
            # Double back on the spine, then leave before the tiles disappear.
            # Reverse at the last bend so neither spawn can hit the ship.
            route = [(31, "Space ArrowDown"), (5, "Space ArrowRight"),
                     (14, ""), (6, "ArrowLeft")]
        elif self.kat_level == 5:
            # Disable one central server, then bracket both top servers.
            # Leave the track between the bombs intact until the first wave.
            route = [(17, "Space ArrowRight"), (4, "Enter ArrowRight"),
                     (2, "Space ArrowLeft"), (44, "ArrowLeft"),
                     (3, "Space ArrowLeft"), (4, "ArrowLeft")]
        elif self.kat_level > 5:
            # Advance the last completion panel to the victory message.
            self.kat_check = True
            self.kat_level = 1
            return Action("press_key", {"key": "Space", "hold_ms": 50},
                          {"event": "advance", "recovery": recover})
        elif self.kat_level >= 3:
            # On the horizontal server lane, turn right at the first cut.
            # Let the ship cross the server without planting on it.
            # Later waves arrive one second later per stage. Keep one exit
            # open until the wave appears, then let the second charge go off.
            delay = 20 * (self.kat_level - 3)
            route = [(7, "Space")]
            if delay:
                route.append((delay + 3, "ArrowLeft"))
            # After the initial half-second control lock, Enter takes effect
            # immediately. Shorten the first hold so we don't mine the server.
            route.extend([(4 if delay else 6, "Enter ArrowLeft"),
                          (2 if delay else 6, "Space ArrowRight"),
                          (12 if delay else 8, ""), (18, "Space ArrowRight")])
        else:
            # Reverse through the bridge to the lower pair, then teleport
            # northbound and sweep all three upper junctions before escaping.
            route = [(24, "Space ArrowUp"), (2, "Enter Space"),
                     (20, "Space ArrowLeft"), (8, "Space ArrowUp"),
                     (17, "ArrowUp")]
        steps = [{"keys": keys.split(), "duration_frames": duration}
                 for duration, keys in route]
        steps.append({"keys": [], "duration_frames": 0})
        return Action("sequence", {"steps": steps},
                      {"event": "recover" if recover else "cut", "level": self.kat_level})
