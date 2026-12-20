"""Cooperate on P1 board coverage using legal moves for both players."""
import cv2
import numpy as np
from gga.protocol import Action
from v23_orbits import Agent as SurveyBase


def dom_board(im):
    if im is None or im.shape[:2] != (1000, 1600):
        return None
    # Sample well inside each square. Non-corner tiles are dimmed at setup.
    pixels = im[278:863:30, 515:1100:30].astype(np.float32)
    if np.mean(np.ptp(pixels, axis=2) > 18) < .90:
        return None
    if np.median(pixels.max(axis=2)) < 155:
        pixels[1:-1] = (pixels[1:-1] - 44) / .45 + 44
        pixels[[0, -1], 1:-1] = (pixels[[0, -1], 1:-1] - 44) / .45 + 44
    # Cluster the five fill colours anew each turn.
    tiles = np.full((20, 20), -1, np.int32)
    for label in range(5):
        missing = tiles < 0
        if not missing.any():
            break
        sample = pixels[missing][0]
        tiles[missing & (np.max(np.abs(pixels - sample), axis=2) < 30)] = label
    if np.any(tiles < 0):
        return None
    brightness = [int(im[205:241, x:x+145].max()) for x in (500, 955)]
    return tiles, int(brightness[1] > brightness[0])


def dom_area(grid, seed):
    # Replace just the connected component at the player's starting corner.
    mask = grid.copy()
    cv2.floodFill(mask, None, (seed[1], seed[0]), 9)
    return mask == 9


def dom_choices(grid, corner, other):
    mine = dom_area(grid, corner)
    theirs = dom_area(grid, other)
    pool = ~(mine | theirs)
    choices = []
    for colour in np.unique(grid[pool]):
        if colour in (grid[corner], grid[other]):
            continue
        board = grid.copy()
        board[mine] = colour
        growth = int(dom_area(board, corner).sum() - mine.sum())
        location = tuple(map(int, np.argwhere(grid == colour)[0]))
        choices.append((growth, int((grid == colour).sum()), location))
    return choices


class Agent(SurveyBase):
    def reset_game(self, info):
        super().reset_game(info)
        self.dom_corners = []
        self.dom_due = 0

    def step(self, obs, tools):
        info = obs.info or {}
        controls = info.get("controls", "").lower()
        if not ("corner cell" in controls and "neither player" in controls
                and "skip turn" in controls):
            return super().step(obs, tools)
        if obs.elapsed_s <= self.last_elapsed:
            self.reset_game(info)
        self.last_elapsed = obs.elapsed_s
        if obs.frame < self.dom_due:
            return Action("skip")
        im = cv2.imdecode(np.frombuffer(obs.image, np.uint8), cv2.IMREAD_COLOR)
        state = dom_board(im)
        self.dom_due = obs.frame + 8
        if state is None:
            if im is not None and im.shape[:2] == (1000, 1600):
                if np.count_nonzero(im[574:599, 530:640, 1] > 160) > 60:
                    self.dom_due = obs.frame + 20
                    self.dom_corners = []
                    return Action("click", {"x":575, "y":586}, {"event":"close"})
            return Action("skip")
        grid, side = state
        if len(self.dom_corners) < 2:
            if side != len(self.dom_corners):
                return Action("skip")
            free = [(r,c) for r in (0,19) for c in (0,19)
                    if all(grid[r,c] != grid[p] for p in self.dom_corners)]
            if not free:
                return Action("skip")
            select = min if side else max
            cell = select(free, key=lambda p: int(dom_area(grid,p).sum()))
            self.dom_corners.append(cell)
            event = "corner"
        else:
            mine, other = self.dom_corners[side], self.dom_corners[1-side]
            choices = dom_choices(grid, mine, other)
            if not choices:
                return Action("skip")
            if side:
                # Both sides are controlled by this agent. Release the
                # previous colour while claiming as little new area as possible.
                _, _, cell = min(choices)
                event = "release"
            else:
                _, _, cell = max(choices)
                event = "expand"
        return Action("click", {"x":515 + 30*cell[1], "y":278 + 30*cell[0]},
                      {"event":event, "side":side, "cell":cell})
