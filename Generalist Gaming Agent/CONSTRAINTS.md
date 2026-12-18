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
- 2026-12-11: Two-minute calibration finished sequentially on Windows. Valid episodes were 55/58
  idle, 104/116 random, and 102/116 explorer. Cavebots has no reader. After three retries, 2 idle,
  10 random, and 12 explorer episodes still ran below 0.95x real time. Star Crasher ran at
  0.160-0.174x with random and explorer across both seeds. Exclude failed units when computing
  floors, references, or paired comparisons. The exact game/seed exclusions and speeds are in
  each local gga_eval/runs/cal_*_2m/gate.txt. All 290 episode records are saved locally.
- 2026-12-11: Random-agent Asteroid Capitalist seed B at ten minutes finished below the speed cutoff on the original attempt and all three retries (final speed 0.915x). Exclude this unit from paired duration comparisons. The final verdict is in gga_eval/runs/duration_random_10m/gate.txt.

- 2026-12-12: The two fresh development runs each passed 70/82 episodes after retries. Exclude failed pairs from the comparison. Retain the game/seed evidence and exhausted retry reasons in `gga_eval/runs/v2_dev_{explorer,v2}_2m/gate.txt`. The +1.0000 on Lovely Drive outweighed the total v2 gain, so a higher pooled mean alone cannot justify promotion.

- 2026-12-12: V3 dev retained 70/82 valid episodes. Use only 43 matched scored pairs and average by game, since Blarglike seed B exhausted retries. See `gga_eval/runs/v3_dev_2m/gate.txt` and `v3_dev_comparison.csv`.

- Rogue Reversal stylesheet-v2: the corrected explorer baselines failed the 0.95x speed gate after three retries per seed (0.946x and 0.947x). The raw values of 28 and 29 are diagnostic only. Use validated corrected baselines and match asset revisions when comparing episodes.

- 2026-12-13: V5b full development comparison retained 68/82 explorer and 65/82 candidate episodes. Use matched valid seeds and game revisions. Two wins occurred with zero text-target clicks, so check action traces before attributing score changes to the detector. See v5b_dev_comparison.csv.

- 2026-12-14: V6 issued 99 and 101 explicit release sequences on Ranger Down with zero score both times. Inspect movement and item collection separately before treating a release event as evidence of progress. See v6_dev_comparison.csv.

- 2026-12-14: Upload the complete notebook from notebooks/ for competition runs. The standalone v6 Python file failed on Kaggle because v5b_text_buttons was missing. Verify the server loads Agent and the run produces submission.parquet before submitting.

- 2026-12-15: V7 logged zero decisions with a cooldown across 82 DEV episodes. Test whether the same screen and action recur before using memory to explain gains. Both seeds of Star Crasher, Far From Ground Control, Dodge That Shit, Backspace Figadore, Captain Katamov and Rogue Reversal stayed below 0.95 speed after three retries. Exclude their slow runs.

- 2026-12-16: V8a and v8b blocked Space on Super Section because it restarts the game, although it also starts play. Check dual-use keys before suppressing menu inputs. Petty Kingdoms received 19 identical clicks from 24 applied Qwen suggestions. Blarglike and Sopwith Back were too slow on both seeds for both agents, so use the 20-game paired v6 score of 0.4346 for this comparison.

- 2026-12-16: V9a sent Space on Super Section but the final seed B retry stayed at zero. Both seeds ran below 0.95 after three retries. Do not infer success from issuing the key. The same speed check excluded Star Crasher, Dodge That Shit, Far From Ground Control, Backspace Figadore, Captain Katamov, Rogue Reversal and Sopwith Back. Compare saved v6 only on the matched games.

- 2026-12-17: V9b clicked Start earlier on Petty Kingdoms. The first positive reading was one region on both seeds vs two for v6. V6 clicked the player controls before starting. Log the opening configuration and region count before attributing the outcome to gameplay. No repeated Recruit suggestions were needed to reproduce the one-region result.

- 2026-12-18. V10a observed 2,121 responses without a bonus on the two-minute screen. At ten minutes it issued 121 bonuses and lost on both seed means. Separate camera movement, visible response and goal progress. Check target size before downsampling. A six-pixel marker becomes 0.36 pixels at 96 × 60. Test native-resolution regions and record short frame sequences around holds and releases before changing action selection.

- 2026-12-18. V10b reached the Bridge the Gap proxy ceiling in under seven seconds on both seeds. Log raw peaks alongside clipped scores. Verify controller activation before claiming transfer. Gravity Golf detected targets but never fired a timed shot. Recheck an unchanged fallback on a fresh baseline when its outcomes shift.

- 2026-12-18. Separate menu and retry improvements from steering. Fixed height with the same restart logic averaged 2,061.5 m on Roads at two minutes, compared with 4,050 m using obstacle gaps. Use raw distance once scores clip.

- 2026-12-18. Keep one DEV game active until its result is repeatable on both seeds at ten minutes. Record unsuccessful probes in GAME_NOTES.md. On Fat Kids Trampoline labels persist behind the end overlay. Check for frozen images and verify fresh scoring after Escape. Report raw and clipped results together.

- 2026-12-18. Timed screenshots every 50 ms revealed gravity-driven reversals between 200 ms decisions. Check actual frame gaps. Use raw holes for Gravity Golf because the local denominator is missing. Validate level changes visually and account for seed A clearing one hole unattended.

- 2026-12-18. A bouncing object can return to almost the same position across consecutive decisions. Check the intervening images before accepting a stationary estimate. For Gravity Golf, verify a new marker and layout after the ball disappears.
