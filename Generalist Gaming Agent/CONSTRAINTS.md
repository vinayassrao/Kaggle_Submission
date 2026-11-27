# Constraints learned from failures

Read before planning each iteration (WORKFLOW.md, learning edge). One line per lesson: what happened,
the rule it produced, and where the evidence is.

- 2026-11-27: `gga.game` crashed at teardown on Windows (`signal.SIGKILL` missing) and `render_stats`
  failed on `os.getloadavg`. Rule: run the harness only through `gga_eval/compat.py`; never edit `data/`.
- 2026-11-27: the calibration run was stopped by Claude Code because the PC ran out of memory while
  another heavy job (a different project) ran beside it (19 of 58 idle episodes saved). Rule: long
  suite runs must be resumable (`run_suite --resume`) and must write each finished episode to disk at
  once; check free RAM before starting a multi-hour run.
- 2026-11-27: the jam readers' sha256 pins were recomputed from the file at import (pinning nothing).
  Rule: every reader pins a fixed sha256 recorded in the code.
- 2026-11-27: cavebots (Go WASM) has no reader yet. Rule: cavebots is not scored locally; any
  reported local mean says it excludes cavebots.
