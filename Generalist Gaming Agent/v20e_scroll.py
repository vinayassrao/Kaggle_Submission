"""Explore a scrolling island by matching the visible tile grid."""
from collections import deque, Counter
import cv2
import numpy as np
from gga.protocol import Action
from v19f_pair import Agent as DriveBase


RANGER_DIRS = ((0,1,"d"),(-1,0,"w"),(1,0,"s"),(0,-1,"a"))


def island_view(image):
    if image is None or image.shape[:2] != (1000,1600):
        return None
    # Sample the centre of each enlarged pixel. Brightness adapts to night.
    indices = ((np.arange(160)+.5)*6.25).astype(int)
    p = image[indices[:,None],indices+300].max(axis=2)
    bit = p > (float(p.max())+p.min())/2
    if abs(int(bit[:16,18:110].sum())-306)>12:
        return None
    tiles = (~bit[16:,16:]).reshape(9,16,9,16)
    return tiles.sum(axis=(1,3)),tiles[:,:8].sum(axis=(1,3))


class Agent(DriveBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.island_reset()

    def island_reset(self):
        self.loc = (0,0)
        self.world = {}
        self.visits = Counter()
        self.searched = Counter()
        self.blocked = Counter()
        self.stalled = 0
        self.last_ruin = None
        self.expected = None
        self.before = None
        self.dismiss = 0
        self.ranger_until = 0

    def continued_after_prompt(self, counts):
        """Check whether an interaction simply moved the camera one tile."""
        if self.expected is None or self.before is None:
            return False
        dy = self.expected[0] - self.loc[0]
        dx = self.expected[1] - self.loc[1]
        # Trim wrapped cells and ignore fog shared by unrelated maps.
        old = self.before[1:8, 1:8]
        shifted = self.before[1+dy:8+dy, 1+dx:8+dx]
        now = counts[1:8, 1:8]
        visible = (shifted != 128) & (now != 128)
        overlap = np.count_nonzero(visible)
        matches = np.count_nonzero(visible & (shifted == now))
        stationary = np.count_nonzero(visible & (old == now))
        return overlap >= 16 and matches >= .8 * overlap and matches > stationary

    def island_update(self, board):
        counts, tops = board
        if self.expected is not None:
            target = self.expected
            dy,dx = target[0]-self.loc[0],target[1]-self.loc[1]
            old = self.before
            shifted = np.roll(old,(-dy,-dx),axis=(0,1))
            region = np.s_[1:8,1:8]
            if np.sum(counts[region]==shifted[region]) > np.sum(counts[region]==old[region]):
                self.loc = target
            else:
                self.blocked[target] += 1
            self.expected = None
        y,x = self.loc
        self.visits[self.loc] += 1
        for i,j in np.ndindex(9,9):
            darkness = int(counts[i,j])
            if darkness==128 or (i==4 and j==4):
                continue
            t = (y+i-4,x+j-4)
            # Only filled area and upper-half coverage, no sprite stored.
            if (darkness,int(tops[i,j])) in ((61,15),(82,39),(88,21)):
                kind = "ruin"
            elif darkness in (70,71):
                kind = "ranger"
            elif darkness in (123,139):
                kind = "supply"
            elif darkness<=28:
                kind = "land"
            else:
                kind = "wall"
            self.world[t] = "land" if kind=="ranger" and self.searched[t] else kind
        self.world[self.loc] = "land"
        self.before = counts

    def island_move(self):
        q = deque([(self.loc,None,0)])
        seen = {self.loc}
        best,move = -1e6,None
        while q:
            (y,x),first,dist = q.popleft()
            for dy,dx,key in RANGER_DIRS:
                t = y+dy,x+dx
                if t in seen:
                    continue
                seen.add(t)
                action = first or (key,t)
                kind = self.world.get(t)
                if kind=="wall" or self.blocked[t]>2:
                    continue
                if kind=="ruin" and self.searched[t]<12:
                    score = 80-dist
                elif kind=="ranger" and not self.searched[t]:
                    score = 100-dist
                elif kind=="supply" and not self.searched[t]:
                    score = 35-dist
                elif kind is None:
                    # Prefer an edge that opens onto unseen terrain over
                    # walking back into a narrow pocket along the shore.
                    unknown = sum((t[0]+i,t[1]+j) not in self.world
                                  for i in range(-3,4) for j in range(-3,4))
                    score = 10-dist + .14*unknown + .002*x
                elif kind=="land":
                    q.append((t,action,dist+1))
                    score = -200-dist-self.visits[t]*5
                else:
                    continue
                if score>best:
                    best,move = score,action
        if move is None:
            self.island_reset()
            return "d","recover"
        key,target = move
        kind = self.world.get(target,"unknown")
        if kind in ("ruin","ranger","supply"):
            self.searched[target]+=1
        self.last_ruin = target if kind=="ruin" else None
        if kind != "ruin":
            self.expected = target
        return key,kind

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description","").lower()
        controls = info.get("controls","").lower()
        if not ("island" in desc and "tile" in controls and "keyup" in controls):
            return super().step(obs,tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame<self.ranger_until:
            return Action("skip")
        board = island_view(cv2.imdecode(np.frombuffer(obs.image,np.uint8),cv2.IMREAD_COLOR))
        if board is None:
            self.dismiss += 1
            key = "Escape" if self.dismiss%8==0 else "Space"
            kind = "confirm"
            if self.dismiss>14:
                self.island_reset()
        else:
            # A fresh island has fog and water around the starting beach.
            # Do not carry the previous island's walls into the new game.
            changed = self.before is not None and np.sum(self.before!=board[0])>36
            restart = self.dismiss>=2 and changed and np.sum(board[0]==128)>10
            if restart and self.continued_after_prompt(board[0]):
                restart = False
            if restart or self.stalled>=36:
                self.island_reset()
            if self.last_ruin is not None and self.dismiss == 1:
                self.searched[self.last_ruin] = 12
            self.dismiss = 0
            ntiles = len(self.world)
            self.island_update(board)
            self.stalled = self.stalled+1 if len(self.world)==ntiles else 0
            key,kind = self.island_move()
        self.ranger_until = obs.frame+8
        return Action("press_key",{"key":key,"hold_ms":50},
                      {"event":kind,"loc":self.loc,"seen":len(self.world)})
