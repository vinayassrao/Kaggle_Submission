"""Register our score readers with the published harness, without editing data/.

install() fills gga.readers.READERS (empty in the participant dataset) and provides the withheld
gga.readers.pause module that gga/browser.py imports whenever a game has a reader. Our stub does
nothing: no in-game pause policy (the host's policy is unknown; see README).
"""
from __future__ import annotations

import sys
import types


def install() -> dict:
    import gga.readers as readers
    if "gga.readers.pause" not in sys.modules:
        pause = types.ModuleType("gga.readers.pause")
        pause.without_pause = lambda reader: reader
        pause.pause_input_script = lambda game_id: None
        sys.modules["gga.readers.pause"] = pause
        readers.pause = pause
    from . import jam, sample
    readers.READERS.update(jam.READERS)
    readers.READERS.update(sample.READERS)
    return readers.READERS
