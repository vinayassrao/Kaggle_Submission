r"""Play one game with one agent: the harness's own `python -m gga.game`, run through compat.

    E:\envs\kaggle\Scripts\python.exe gga_eval\play.py --game off_line --agent gga_eval\agents\idle.py --minutes 1

Arguments are those of gga.game (--game, --agent, --minutes, --video-dir). Relative agent paths are
resolved from the current directory before the harness changes into its own root.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compat  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    for flag in ("--agent", "--video-dir"):
        if flag in argv:
            i = argv.index(flag) + 1
            if argv[i].endswith(".py") or flag == "--video-dir":
                argv[i] = str(Path(argv[i]).resolve())
    root = compat.setup()
    os.chdir(root)
    sys.argv = ["gga.game", *argv]
    from gga import game
    game.main()
