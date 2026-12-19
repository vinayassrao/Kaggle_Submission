"""Match flat-colour silhouettes and drag each piece onto its grey twin."""
import cv2
import numpy as np
from gga.protocol import Action
from v21d_survey import Agent as SurveyBase


def grid_pairs(image, prior, failed):
    height, width = image.shape[:2]
    top = round(.11 * height)
    board = image[top:]
    grey = cv2.inRange(board, (79,79,79), (91,91,91))
    # Approximate the number of cells across from the visible hole count.
    n = sum(cv2.contourArea(c)>140 for c in
            cv2.findContours(grey, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
    if not n:
        return [], prior
    kernel = np.ones((3,3),np.uint8)
    spread = cv2.subtract(cv2.dilate(board,kernel),cv2.erode(board,kernel))
    flat = cv2.inRange(spread, (0,0,0), (2,2,2))
    # The textured background repeats every quarter of the viewport.
    # Discard repeated colours, especially for small or narrow leftovers.
    sparse = width == 1600 and n <= max(6, prior*prior//20) and prior >= 7
    if sparse:
        # A narrow piece may have almost no perfectly flat pixels.
        # Keep outliers even at edges if two other tiles agree it changed.
        votes = np.zeros_like(grey)
        for offset in (400,800,1200):
            delta = cv2.absdiff(board,np.roll(board,offset,axis=1))
            votes += cv2.inRange(delta,(0,0,0),(16,16,16)) == 0
        flat = cv2.inRange(votes,2,3)
        grey = cv2.dilate(grey,np.ones((3,3),np.uint8))
    # Subsample identical relative positions in every cell. Compare all
    # candidate grids by the amount of matching foreground they explain.
    guess = int(np.ceil(np.sqrt(2.6*n*width/(.9*height))))
    candidates = {max(3,k) for k in (guess-1,guess,guess+1,prior,prior+1,prior+2)}
    if guess + 1 < prior:
        candidates = {prior}
    best = -1
    answer = [],prior
    for cols in sorted(candidates):
        cell = width//cols
        if cell < 30:
            continue
        rows = round((height-top)/cell)
        if rows*cell>height-top+10:
            rows -= 1
        cut = np.minimum(cell-1, ((np.arange(36)+.5)*cell/36).astype(int))
        ys = np.minimum(len(board)-1, np.arange(rows)[:,None]*cell+cut)
        xs = np.arange(cols)[:,None]*cell+cut
        def sample(mask):
            return (mask[ys[:,None,:,None],xs[None,:,None,:]]>0).reshape(rows*cols,-1)
        holes = sample(grey if sparse else grey & flat)
        colour = sample(flat) & ~holes
        a = np.flatnonzero(colour.sum(axis=1)>(18 if sparse else 60))
        b = np.flatnonzero(holes.sum(axis=1)>(18 if sparse else 70))
        if not len(a) or not len(b):
            continue
        pts = lambda i: (int(i%cols)*cell+cell//2, top+int(i//cols)*cell+cell//2)
        A,B = colour[a].astype(np.float32),holes[b].astype(np.float32)
        # Dice overlap favours equal silhouettes and penalizes missing area.
        dice = (2*(A@B.T))/(A.sum(axis=1)[:,None]+B.sum(axis=1))
        covered = (dice.max(axis=0)**4 * B.sum(axis=1)).sum()*cell**2
        if covered<=best:
            continue
        best = covered
        used = set()
        pairs = []
        for idx in np.argsort(-dice.ravel()):
            i,j = divmod(int(idx),len(b))
            if dice[i,j] < (.15 if sparse else .25):
                break
            p,q = pts(a[i]),pts(b[j])
            if p in used or q in used or (p,q) in failed or p==q:
                continue
            used.update((p,q))
            pairs.append((p,q))
        answer = pairs,cols
    return answer


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.shape_due = 0
        self.columns = 4
        self.failed = set()
        self.last_board = None

    def step(self, obs, tools):
        info = obs.info or {}
        desc = info.get("description", "").lower()
        controls = info.get("controls", "").lower()
        if not ("shapes" in desc and "hole" in controls and "outline" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.shape_due:
            return Action("skip")
        image = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return Action("skip")
        board = cv2.resize(image[110:],(128,72),interpolation=cv2.INTER_AREA)
        if self.last_board is None or np.count_nonzero(cv2.absdiff(board,self.last_board)>35)>board.size*.15:
            self.failed.clear()
        self.last_board = board
        pairs,self.columns = grid_pairs(image,self.columns,self.failed)
        pairs = pairs[:64]
        if not pairs:
            self.failed.clear()
        self.failed.update(pairs)
        steps = []
        for (x,y),(u,v) in pairs:
            steps.extend([
                {"x":x,"y":y,"buttons":["left"],"duration_frames":1},
                {"x":u,"y":v,"buttons":["left"],"duration_frames":1},
                {"x":u,"y":v,"buttons":[],"duration_frames":1},
            ])
        self.shape_due = obs.frame + len(steps) + 6
        if not steps:
            return Action("skip", {}, {"event":"no_pairs"})
        return Action("sequence", {"steps":steps}, {"event":"match", "pairs":len(pairs), "cols":self.columns})
