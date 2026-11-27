"""Make the published harness (data/generalist-gaming-agent/gga) usable from our code on Windows
without editing any file under data/.

- puts the harness root first on sys.path (as the Kaggle inference server does);
- points Playwright at the browsers installed on E: unless PLAYWRIGHT_BROWSERS_PATH is set;
- Windows only: signal.SIGKILL does not exist there (agent_worker.close() uses it in a
  posix-only branch, but the attribute is read unconditionally), so alias it to SIGTERM.
"""
from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
GGA_ROOT = Path(os.environ.get("GGA_ROOT", COMP / "data" / "generalist-gaming-agent"))
DEFAULT_BROWSERS = Path(r"E:\envs\ms-playwright")


def setup() -> Path:
    if not (GGA_ROOT / "gga" / "protocol.py").is_file():
        raise FileNotFoundError(f"no harness at {GGA_ROOT}; download the competition data from "
                                "https://www.kaggle.com/competitions/generalist-gaming-agent/data "
                                f"and unzip it so that {GGA_ROOT / 'gga'} exists")
    root = str(GGA_ROOT)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    if str(HERE.parent) not in sys.path:
        sys.path.insert(1, str(HERE.parent))
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ and DEFAULT_BROWSERS.is_dir():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(DEFAULT_BROWSERS)
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = signal.SIGTERM
    if not hasattr(os, "getloadavg"):
        def _no_loadavg():
            raise OSError("os.getloadavg is not available on this platform")
        os.getloadavg = _no_loadavg
    os.environ.setdefault("GGA_HEADLESS", "1")
    return GGA_ROOT
