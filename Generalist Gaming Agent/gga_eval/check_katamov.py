"""Replay the final HUD checks against two local ten-minute traces."""
import argparse
import json
from pathlib import Path

import cv2
import compat

compat.setup()
from v36k_perfect import kat_victory


def check(folder):
    episode = json.loads((folder / "episode.json").read_text(encoding="utf8"))
    stats = episode["render_stats"]
    assert episode["status"] == "ok" and episode["action_errors"] == 0
    assert stats["speed"] >= .95 and stats["game_s"] >= 600
    assert episode["raw_best"] == episode["reading"]["value"] == 13000
    steps = [json.loads(line) for line in
             (folder / "steps.jsonl").read_text(encoding="utf8").splitlines()]
    finishes = [s for s in steps if s.get("meta", {}).get("event") == "perfect_finish"]
    assert len(finishes) == 1
    finish = finishes[0]["t"]
    assert all(s["tool"] == "skip" for s in steps if s["t"] >= finish)
    frames = sorted((folder / "frames").glob("*.jpg"))
    assert not kat_victory(frames[0].read_bytes())
    assert kat_victory(frames[-1].read_bytes())

    # Change only the thousands digit in memory. The current online and
    # offline fields of the successful frame supply glyphs 0, 1 and 2.
    im = cv2.imread(str(frames[-1]), cv2.IMREAD_GRAYSCALE)
    for digit, left in enumerate((408, 527, 538, 890)):
        test = im.copy()
        test[196:213, 890:901] = im[196:213, left:left+11]
        ok, encoded = cv2.imencode(".jpg", test)
        assert ok and kat_victory(encoded.tobytes()) == (digit == 3), digit
    print(folder.parent.name, "perfect finish", finish, "speed", stats["speed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path,
                        default=Path(__file__).parent / "runs" / "v36k_perfect_10m")
    run = parser.parse_args().run
    for seed in ("a", "b"):
        check(run / seed / "captain_katamov")
