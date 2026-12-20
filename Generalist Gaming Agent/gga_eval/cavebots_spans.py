"""Report uninterrupted visible resource-bar spans, separately from any scores."""
import csv
from pathlib import Path

import cv2

root = Path(__file__).resolve().parent / "runs"
folders = ("v34_control_10m", "v34_mine_2m", "v34b_power_2m", "v34c_defend_10m")


def active(path):
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if im is None or im.shape[:2] != (225, 400):
        raise ValueError(path)
    return all(cv2.countNonZero(cv2.inRange(im[206:222, x:x+43], (120, 100, 0),
                                             (255, 255, 195))) > 18 for x in (5, 140, 273))


def spans(frames):
    start = last = None
    for frame in frames:
        t = int(frame.stem) / 20
        if active(frame):
            if start is None:
                start = t
            elif t - last > 1.2:
                yield start, last
                start = t
            last = t
        elif start is not None:
            yield start, last
            start = None
    if start is not None:
        yield start, last


if __name__ == "__main__":
    for folder in folders:
        with (root / folder / "episodes.csv").open() as f:
            for row in csv.DictReader(f):
                assert row["status"] == "ok" and float(row["speed"]) >= .95
                assert row["action_errors"] == "0" and row["game"] == "cavebots"
                files = sorted((root / folder / row["seed"] / "cavebots" / "frames").glob("*.jpg"))
                print(folder, row["seed"], len(files), list(spans(files))[:12])
