"""V6 with persistent visual feature tracks and delayed action measurements."""
from collections import deque

import cv2
import numpy as np

from v6_control_semantics import Agent as ExplorerBase


class FeatureTracks:
    """Track corners at the explorer's 96 x 60 resolution, in pixels per observation."""

    def __init__(self):
        self.image = None
        self.points = np.empty((0, 2), np.float32)
        self.ages = np.empty(0, np.int32)

    def update(self, gray):
        img = gray.astype(np.uint8)
        prev, pts, ages = self.image, self.points, self.ages
        self.image = img
        self.points, self.ages = pts[:0], ages[:0]
        scene = prev is None or np.mean(cv2.absdiff(img, prev)) > 40
        result = dict(tracked=0, persistent=0, scene=bool(scene), local=0.)
        if not scene and len(pts):
            opts = dict(winSize=(9, 9), maxLevel=1,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, .03))
            nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev, img, pts, None, **opts)
            back, valid, _ = cv2.calcOpticalFlowPyrLK(img, prev, nxt, None, **opts)
            good = ((ok.ravel() == 1) & (valid.ravel() == 1) & (err.ravel() < 22)
                    & (np.linalg.norm(back-pts, axis=1) < .8)
                    & (nxt >= 1).all(axis=1) & (nxt < np.array(img.shape[::-1])-1).all(axis=1))
            self.points, self.ages = nxt[good], ages[good]+1
            old = self.ages >= 2
            result.update(tracked=len(self.points), persistent=int(old.sum()))
            if old.sum() >= 5:
                flow = (self.points-pts[good])[old]
                common = np.median(flow, axis=0)
                residual = flow-common
                lengths = np.linalg.norm(residual, axis=1)
                # Second strongest feature rejects a single stray corner.
                j = int(np.argsort(lengths)[-2])
                x, y = self.points[old][j]
                result.update(local=round(float(lengths[j]), 3),
                              common=[round(float(z), 2) for z in common],
                              point=[round(float(x), 1), round(float(y), 1)],
                              vector=[round(float(z), 2) for z in residual[j]])
        if len(self.points) < 30:
            mask = np.full_like(img, 255)
            for x, y in self.points:
                cv2.circle(mask, (int(x), int(y)), 4, 0, -1)
            new = cv2.goodFeaturesToTrack(img, 48-len(self.points), .025, 5, mask=mask)
            if new is not None:
                self.points = np.vstack((self.points, new.reshape(-1, 2)))
                self.ages = np.concatenate((self.ages, np.zeros(len(new), np.int32)))
        return result


class Agent(ExplorerBase):
    def reset_game(self, info):
        super().reset_game(info)
        self._clear_tracks()

    def _clear_tracks(self):
        self.tracker = FeatureTracks()
        self.pending = None
        self.responses = {}
        self.last_motion = None

    def _credit(self, reward):
        # V6 calls this once after decoding the frame, before picking another action.
        m = self.tracker.update(self.prev)
        self.telemetry = m
        last = self.receipt
        if m["scene"]:
            self.pending = None
            self.responses.clear()
        if self.pending is not None:
            p = self.pending
            if p["effect"] is None:
                if (not last.get("ok") or last.get("tool") != p["tool"]
                        or last.get("notice") or last.get("frame") is None):
                    self.pending = None
                else:
                    p["effect"] = last["frame"]
            if self.pending is not None:
                delay = self.frame_now - p["effect"]
                if delay > 8 or delay < 0:
                    self.pending = None
                elif delay == 0:
                    # The observation on the input boundary precedes its visual response.
                    p["before"] = m
                else:
                    self.pending = None
                    before = p["before"]
                    m.update(source=p["turn"], lag=delay, bonus=0.)
                    if before["persistent"] >= 5 and m["persistent"] >= 5:
                        gain = m["local"] - before["local"]
                        m["delta"] = round(gain, 3)
                        arm = p["arm"]
                        if arm and arm == self.arm and arm[0] != "idle":
                            evidence = self.responses.setdefault(arm, deque(maxlen=5))
                            evidence.append(gain)
                            # Motion is evidence of control, not necessarily progress.
                            if len(evidence) >= 3 and reward > 0 and sum(z > .35 for z in evidence) >= 3:
                                m["bonus"] = round(min(.15, max(0., float(np.median(evidence))*.08)), 4)
                                reward += m["bonus"]
        self.last_motion = m
        super()._credit(reward)

    def step(self, obs, tools):
        self.receipt = obs.last_action or {}
        self.frame_now = obs.frame
        if self.receipt.get("dropped"):
            self._clear_tracks()
        if self.frame_now is None or self.receipt.get("notice") or self.receipt.get("ok") is False:
            self.pending = None
        action = super().step(obs, tools)
        action.meta["motion"] = self.telemetry
        if action.tool != "skip" and self.frame_now is not None:
            self.pending = dict(turn=self.t, tool=action.tool, arm=self.arm,
                                effect=None, before=self.last_motion)
        return action
