# Generalist Gaming Agent

Competition: https://www.kaggle.com/competitions/generalist-gaming-agent (GARC, Research Code Competition, $50,000, medals and points)

Build **one offline agent** that plays **32 real-time browser games across 10 genres** (platformers, shooters, puzzles, racing, ...) from raw screen frames, using mouse and keyboard input. Each game gives the agent only a short brief of its goal and controls. Four games are shipped for practice; the other 28 are hidden until evaluation.

**Metric:** per game, `score = min(1, max(0, (value - floor) / (human - floor)))`. 0 means no better than doing nothing, 1 means the agent matched the human baseline. Each game runs for 10 minutes of game time.
**Leaderboard:** public = mean over 16 games (including the 4 sample games); private = mean over the other 16, and that decides the final rank. The better private score of up to 2 selected submissions counts.
**Submission:** a Kaggle notebook (internet off, at most 9 h on CPU or GPU, RTX Pro 6000 96 GB available) that writes `/kaggle/working/agent.py` with an `Agent` class and then runs `GGAInferenceServer().run()` in its last cell. The score appears about 6 hours after submitting.

## Best public score

V45 scored **0.184** on the public leaderboard, up 0.113 from v6. Kaggle accepted the private offline notebook on December 30, 2026. Local checks covered 41 development games with two ten-minute episodes per game. Cavebots used a visual survival check. The leaderboard result is an aggregate across 16 games, so the contribution of each controller is unknown.

## Timeline

| Date (23:59 UTC) | Event |
|---|---|
| 2026-11-23 | Start |
| 2027-02-22 | Entry and team merger deadline |
| 2027-03-01 | Final submission deadline |

## How the harness works

Read from `gga/protocol.py`, `game.py`, `runner.py`, `lockstep.py`, `browser.py`, `state.py`, `scoring.py`, `spec.py`, `agent_worker.py` and `kaggle_evaluation/gga/gga_inference_server.py` / `gga_gateway.py` (harness `v0.1.3-266`, agent API 1.3).

### Time model: lockstep, held to the wall clock
- Every page runs on a **virtual clock** (`lockstep.py`, injected before the game's scripts): `performance.now`, `Date`, timers, `requestAnimationFrame`, event timestamps and CSS animations advance only when the harness runs a frame, exactly 50 ms per frame (20 fps). Loads (fetch, XHR, WASM compiles, image decodes) finish in wall time, and the next frame waits for them (up to 10 s), so a game sees them complete at the same frame every run.
- **Episodes cannot run faster than real time.** The virtual frame loop is paced by the browser's real `requestAnimationFrame` and is never allowed ahead of the wall clock: a light game plays at 1.0x, and a heavy one slower (the episode then ends when its wall allowance, budget + 240 s, runs out: `wall_capped`). A 10-minute game costs about 10.3 min of wall time (plus a 15 s load hold off the clock). A 30-game suite at 10 min per game is therefore about 5.3 h per agent per seed; a faster local clock would need our own modified copy of `lockstep.py` and would change the latency rule below (not done; to be tested in Phase 1).
- The game **never waits for the agent**. Decision points (grid points) come every 4 frames (200 ms). A reply counts as received at the frame the game had reached when it arrived (or, on a slow render, the frame a full-speed game would have reached since the hand-out), and **takes effect at the first grid point after that frame**. In practice, a reply within about 130 ms (3 frames) of the hand-out lands at the next grid point, a 1 s reply lands about 5 points later, and the observations in between are never shown (they appear in `history`). A late reply is never dropped.
- **Determinism**: `Math.random` and `crypto` are seeded per page from `GGA_SEED` (default `20260927`; the evaluation uses `crc32("<salt>:<game>")` per game, so its randomness differs from local runs). Engine RNGs seeded from the clock are fixed by the virtual clock. Run-to-run variation therefore comes from the agent's reply timing (and from Web Workers/audio, which stay outside the clock).

### Observation (`Observation`)
`image` (JPEG of the grid point's frame, full viewport; its pixels are the click coordinates), `elapsed_s` (game seconds; drops back near 0 when the next game starts), `frame`, `frames` (the last 4 frames as `(elapsed_s, jpeg)`, the last one is `image`), `history` (up to 8 frames evenly spread between the previous observation and `frames`), `held` (`keys`, `buttons`, `pointer` held after the last reply), `program` / `program_left_s` (the running input program), `last_action` (`tool`, `ok`, `error`, `received_frame`, `run_frame`, `wall_latency_s`, `frame`, plus `replaced` / `dropped`; locally also `notice`), and `info`: `description`, `controls`, `remaining_s`, `width`, `height`, `fps`=20, `grid_frames`=4, `watchdog_frames`=200, `max_keys`=8, `max_steps`=200. **`game_id`, `title` and `genre` are given only for the 4 published sample games**; hidden games get just the description and controls.

### Actions (`Action(tool, params, meta)`)
11 tools: `click`, `move`, `drag`, `scroll`, `press_key` (tap, default 100 ms), `hold_keys`, `key_down`, `key_up`, `wait`, `sequence` (up to 200 steps; each step is the complete set of keys/buttons held plus an optional pointer target and a duration, ≤ 10 s each) and `skip`.
- Every reply except `skip` **replaces** what is left of the running program. Keys the replaced program would have released are released. A refused reply (`ok` false) leaves the program running.
- A program's last state stays held for 10 s after it ends (the watchdog), then everything is released. `skip` does not extend that.
- Key names: printable ASCII or KeyboardEvent names (`ArrowLeft`, `Space`, `Enter`, ...). Aliases such as `space`, `up` and `esc` are accepted. Capital letters are sent as lowercase (hold Shift for a capital). At most 8 keys are held at once.
- `meta` is the agent's own notes, logged and never sent to the game. `params`/`meta` must be plain JSON.
- Limits: `Agent()` is built once before game 1 (startup ≤ 15 min); each `step()` ≤ 90 s, otherwise **the evaluation ends that game** (locally `skip` is played and the game continues). An exception plays `skip`. One Agent plays all 32 games back to back.

### How scoring hooks in (`state.py`, `game.py`, `scoring.py`)
- A per-game `Reader` (in `gga/readers/`, **withheld**: `READERS = {}`) pins game bundle files by sha256 and instruments them while serving (text anchors replaced and/or JavaScript appended; a binary transform for WASM). The page then exposes `globalThis.__ggaGroundTruthRead()` returning `{state, value}` with state ∈ loading / menu / setup / playing / terminal / unavailable. A changed bundle fails closed (no reader, no score).
- `OBSERVER_JS` wraps that function and keeps the **best value of the run**, polled every animation frame, so a peak cannot be missed. The game process also samples it every 1 s. Only `playing`/`terminal` readings count; menu/loading read as 0 and earn nothing. Admin-mode readings void the run.
- **The score is the best value reached at any moment of the 10 minutes** (aggregation `max`, or `min` for lap times), not a sum over attempts: dying and restarting costs only time. Readings after the deadline do not count.
- Normalization: maximize `(value - floor) / (reference - floor)` with floor = max(organizer floor, lowest idle-agent value); minimize `reference / value`; clamped to [0, 1]. The leaderboard is the unweighted mean over games.
- To register our own readers without editing `data/`: fill `gga.readers.READERS` from our code before `gga.game` is imported, and provide a `gga.readers.pause` module (`pause_input_script`, `without_pause`), which `browser.py` imports whenever a reader exists and which is also withheld.

### Evaluation run (`kaggle_evaluation/gga_gateway.py`)
The gateway (its own container, Linux Chromium under Xvfb, software GL) plays every game in a fixed salted order, 10 game-minutes each, with a per-game wall slice of 10 min + 240 s inside an 8 h total. Our notebook runs only the inference server: `agent.step()` is called over gRPC, and the agent may run a local model server.

## Setup

Download the competition dataset (774 MB) from https://www.kaggle.com/competitions/generalist-gaming-agent/data ("Download All") and unzip it into `data/`, so that `data/generalist-gaming-agent/` holds `gga/`, `kaggle_evaluation/`, `assets/` and `kit/`.

Local play on Windows (verified 2026-11-27, Python 3.14 in `E:\envs\kaggle`, headless Chromium 1223 in `E:\envs\ms-playwright`, 685 MB):

```bash
# once
export PLAYWRIGHT_BROWSERS_PATH='E:\envs\ms-playwright'
E:/envs/kaggle/Scripts/python.exe -m pip install playwright==1.60.0 pillow
E:/envs/kaggle/Scripts/python.exe -m playwright install chromium chromium-headless-shell

# one game, from the competition folder (Git Bash)
E:/envs/kaggle/Scripts/python.exe gga_eval/play.py --game off_line --agent gga_eval/agents/idle.py --minutes 1
GGA_DUMP_DIR="$(pwd -W)/gga_eval/runs/phase0/off_line" \
  E:/envs/kaggle/Scripts/python.exe gga_eval/play.py --game off_line --agent gga_eval/agents/random_agent.py --minutes 1
```

`gga_eval/play.py` runs the harness's own `python -m gga.game` unchanged, through `gga_eval/compat.py`. That file puts the harness on `sys.path`, sets `PLAYWRIGHT_BROWSERS_PATH` and `GGA_HEADLESS=1`, and, on Windows, aliases the missing `signal.SIGKILL` (without it `gga.game` crashes at teardown). Nothing under `data/` is edited. `gga.runner` (multi-game sweeps) is Linux-only (`os.killpg`, `os.getloadavg`, `pass_fds`), so our suite runner will drive `gga.game.Game` directly. It prints one JSON line per game (`steps`, `status`, `action_errors`, `frames_seen`, `score`, which is `null` without a reader).

Phase 0 check (random agent, 1 minute per game, run one after another): every sample game finished with status `ok`, 299 decisions (one per 200 ms grid point), 1196 frames (1.0x speed) and 0 refused actions, in about 76 s of wall time per game. Frames saved every 10 s show every game rendering correctly, the WebGL ones included (blarglike: GameMaker; cavebots: Ebitengine/WASM).

| Game | Status | Steps | Frames | Errors |
|---|---|---|---|---|
| asteroid_capitalist | ok | 299 | 1196 | 0 |
| blarglike | ok | 299 | 1196 | 0 |
| cavebots | ok | 299 | 1196 | 0 |
| off_line | ok | 299 | 1196 | 0 |

Differences from the evaluation that remain: Windows headless Chromium with hardware GL vs. Linux Chromium under Xvfb with software GL (rendering speed and pixels may differ), and the local default seed vs. per-game salted seeds. If these turn out to matter, WSL with the kit's Linux Chromium (`data/.../kit/`) is the fallback (it needs an Ubuntu WSL distro installed first).

`gga/protocol.py` documents every observation and action field. Starter notebooks (one LLM agent, one decision model) are in the competition's Code tab.

## Workflow

Work runs as loops and graphs with deterministic gates (`WORKFLOW.md`): every unit has a check a program can fail, failures go back one unit at a time with evidence (`gga_eval/gate.py run` writes `redo.txt`, replayed with `run_suite.py --resume --redo @redo.txt`, at most 3 times), an iteration is accepted only by `gga_eval/gate.py compare` (paired 95% interval above 0 on DEV games), and every failure with a cause becomes a line in `CONSTRAINTS.md`. Kaggle submissions and Kaggle GPU runs are the one human gate.

## Validation (differs from the other competitions)

There is no K-fold CV here: local runs report no score, and the public LB covers only 16 of 32 games, with a 6-hour turnaround. Plan:
1. Build a **local proxy scorer** for the 4 sample games. The harness (`gga/state.py`, `gga/scoring.py`) scores a game through a per-game *reader* that instruments the game's own code; the readers are withheld from the public dataset (`gga/readers/__init__.py` is empty), so we write our own for the sample games. `games.json` gives each one's metric and human reference.
2. Use the public LB only as confirmation. Note that 4 of its 16 games are the sample games we tune on, so it is optimistic.
3. **No game-specific scripts for the sample games.** Several public notebooks (around 0.34 on the public LB) hand-script the 4 sample games by `game_id`. That lifts the public score (4 of its 16 games) but adds nothing to the private LB, which has no sample games. Every agent here plays all 32 games with the same general policy, so its public score is an honest estimate of its private score.
4. A change counts as better only if it improves the proxy on the sample games by more than the run-to-run noise **and** does not overfit to one game (the private LB is entirely unseen games).

## Frozen local calibration and game split (2026-12-11)

[The game registry](gga_eval/suite.json) lists the floor, reference, source, genre, split and scoring eligibility for all 58 games. These values apply to the two-minute local benchmark. The four host samples retain their published references for ten-minute competition episodes.

| Split | Assigned games | Games with a usable scale |
|---|---:|---:|
| Development | 41 | 23 (3 host samples and 20 jam games) |
| Holdout | 17 | 9 (all jam games) |

Use `run_suite.py --games dev` during development and `--games holdout` at milestones. Report the host samples separately (`--games sample`). The jam copy of Off Line shares the development split with the host original. The other jam games were grouped by scoring eligibility, then genre. One third of each eligibility group was allocated to holdout, with genre quotas rounded by largest remainder and ties between games settled by a fixed SHA-256 ordering.

Only episodes with status OK, zero refused actions, a reader and speed of at least 0.95× real time contribute evidence. The floor is the validated idle agent's best reading on seed A. An episode that stayed at a zero-valued menu earns zero. A missing reading during loading supplies no floor. On host games the published floor (default zero) also applies. Cavebots retains its host scale but needs a reader before it can contribute a score.

For jam games, the reference is twice the highest validated random or explorer reading across seeds A and B, provided it beats the floor. This is a local proxy. Each game's entry names the agent and seed that set it. Of the 25 jam games without a usable scale, 19 had no measured gain over idle, three lacked a validated idle floor and three lacked a usable active reading. They keep their split and can still produce raw diagnostics.

To reproduce the registry from the saved runs, run `python gga_eval/build_calibration.py` from the competition folder. Normalized scores use `clip((raw - floor) / (reference - floor), 0, 1)`. Local calibration summaries now contain scores for 32 idle, 64 random and 61 explorer episodes. These counts reflect both the game scale and the validity of each episode.

## Development seed noise and episode duration (2026-12-11)

The two-minute noise estimate pairs the saved A and B scores by game and agent, using only development games with two validated scores. Each game has equal weight. SD is the sample standard deviation of the two suite means. The last column measures the typical size of a game-level change before positive and negative changes cancel in the suite mean.

| Agent and development games | Paired games | Mean A | Mean B | SD of means | Mean absolute A–B gap per game |
|---|---:|---:|---:|---:|---:|
| Random, all | 23 | 0.2891 | 0.3024 | 0.0094 | 0.1352 |
| Random, jam only | 20 | 0.3286 | 0.3430 | 0.0102 | 0.1545 |
| Random, host samples | 3 | 0.0258 | 0.0320 | 0.0044 | 0.0062 |
| Explorer, all | 22 | 0.2835 | 0.3071 | 0.0166 | 0.0377 |
| Explorer, jam only | 19 | 0.3225 | 0.3497 | 0.0192 | 0.0425 |
| Explorer, host samples | 3 | 0.0366 | 0.0370 | 0.0003 | 0.0072 |

Explorer lacks a valid Sopwith Back result for seed B. Idle has only seed A. Two seeds give one observed difference per suite and agent, so these estimates are descriptive. They include game randomness, timing and any agent-state differences between episodes.

The duration study ran the same explorer sequentially for ten minutes on each of four development games and both seeds. All eight final episodes passed the speed, reader and action checks. The table averages the two seeds on the same frozen scale at both durations. The middle column uses the ten-minute episode's own minute-two checkpoint, which controls for timing differences between separate runs.

| Game | Saved 2-minute mean | Minute 2 of long run | Final 10-minute mean |
|---|---:|---:|---:|
| Asteroid Capitalist (host sample) | 0.0677 | 0.0677 | 0.1111 |
| Roads | 0.4951 | 0.4951 | 0.7017 |
| Super Section | 0.4294 | 0.4278 | 1.0000 |
| Terraform | 0.4524 | 0.4921 | 0.7183 |
| **Four-game mean** | **0.3611** | **0.3707** | **0.6328** |

The explorer improved after minute two in all eight long episodes. Super Section hit the normalized ceiling on both seeds, with raw values of 12,407 and 14,555 against a reference of 4,604. Use two minutes for inexpensive development screening and confirm promising changes at ten minutes. This one-agent study measures score growth; comparing the ranking of candidate agents across durations requires another agent. The local evidence is in `gga_eval/runs/cal_random_2m`, `cal_explorer_2m` and `duration_explorer_10m` under the same runs directory.

## Iterations

| Version | Script | Change | Local proxy | Public LB |
|---|---|---|---|---|
| v1 | `v1_drex_baseline.py` | Official Drex Max decision-model starter, unchanged: 255 fixed options (wait, 59 keys, 15x13 click grid), most probable option each turn, 1.25 s per reply | - | 0.062 (starter reference: 0.058; notebook `anayarao/gga-v1-drex-baseline`, startup 177 s of the 900 s allowed) |
| v2 | `v2_brief_recovery.py` | Explorer with brief-directed key probes on quiet screens | 0.3154 vs original explorer 0.2863 on 22 paired dev games; gate failed | Unsubmitted |
| v3 | `v3_stall_recovery.py` | Delay extra key probes until sustained stillness | 0.3457 vs explorer 0.2863 on 22 paired dev games; gate failed | Unsubmitted |
| v4 | `v4_pointer_recovery.py` | Click distinct visual targets during pointer-only recovery | Three-game screen 0.1739 vs 0.1650; both target games stayed at zero | Unsubmitted |
| v5 | `v5_visual_buttons.py` | Locate filled, text-bearing regions in menu screenshots | 0.2205 on the two-game screen; both target seeds stayed at zero | Unsubmitted |
| v5b | `v5b_text_buttons.py` | Search text-line centres after normal openers stall | Two-game screen 0.7475 vs 0.2476. Full paired DEV 0.3681 vs 0.2896 | Unsubmitted |
| v6 | `v6_control_semantics.py` | Menu text, explicit holds and discrete key releases | 0.3984 vs original explorer 0.2837 on 22 paired DEV games | [Notebook version 2](https://www.kaggle.com/code/anayarao/v6-control-semantics-ipynb), submitted 2026-12-14 (59847714), public 0.071 |
| v7 | [v7_action_memory.py](v7_action_memory.py) | Delayed visual feedback and faster key-release decisions | 0.4541 vs v6 0.3984 and explorer 0.2837 on 22 paired DEV games | [Notebook version 1](https://www.kaggle.com/code/anayarao/v7-action-memory), submitted 2026-12-15 (59909439), public 0.059 |
| v8a | [v8a_control_filter.py](v8a_control_filter.py) | Filter gameplay and recovery controls in v6 | 0.4309 vs v6 0.4346 on 20 paired DEV games | Unsubmitted |
| v8b | [v8b_vision_coach.py](v8b_vision_coach.py) | V8a with asynchronous local Qwen3-VL 2B | 0.4210 vs v6 0.4346 on 20 paired DEV games | Local Ollama required |
| v9a | [v9a_control_roles.py](v9a_control_roles.py) | V6 with context-aware control parsing | 0.4085 vs matched v6 0.4132 on 20 DEV games | Unsubmitted |
| v9b | [v9b_menu_advisor.py](v9b_menu_advisor.py) | V6 with local Qwen menu reading and target verification | 0.4840 vs matched v6 0.5536 on seven DEV games | Local Ollama required |
| v10a | [Tracker](v10a_visual_tracking.py) · [Notebook](notebooks/v10a_visual_tracking.ipynb) | V6 with delayed local motion feedback | DEV 0.4035 vs 0.4017, ten-minute screen 0.7844 vs 0.9086 | Not submitted |
| v10b | [Timed pointer](v10b_timed_pointer.py) · [Notebook](notebooks/v10b_timed_pointer.ipynb) | V6 with native-resolution targets and frame-timed release | DEV 0.4217 vs 0.4017, ten-minute screen 0.8253 vs 0.9086 | Not submitted |
| v11 | [Road controller](v11_road_control.py) · [Notebook](notebooks/v11_road_control.ipynb) | V10b plus vertical road shaping | Roads only, 1.0000 vs v6 0.7017 at ten minutes | Not submitted |
| v12 | [Patrol](v12_trampoline.py) · [Notebook](notebooks/v12_trampoline.ipynb) | Two-player edge patrol | Trampoline 0.5000 at 2 min, 1.0000 at 10 min | Not submitted |
| v12b | [Restart](v12b_restart.py) · [Notebook](notebooks/v12b_restart.ipynb) | Escape on a frozen patrol screen | Trampoline 1.0000 at 10 min | Not submitted |
| v13 | [Code](v13_gravity_golf.py) · [Notebook](notebooks/v13_gravity_golf.ipynb) | Fit planet rims and read dotted paths | Gravity Golf only, 7 / 5 holes at 10 min | Not submitted |
| v13b | [Code](v13b_gravity_recovery.py) · [Notebook](notebooks/v13b_gravity_recovery.ipynb) | Recover small goals and increase transfer power | Gravity Golf only, 10 / 7 holes at 10 min | Not submitted |
| v13c | [Code](v13c_canvas.py) · [Notebook](notebooks/v13c_canvas.ipynb) | Limit pointer to canvas and vary short transfers | Gravity Golf only, 10 / 7 holes at 10 min | Not submitted |
| v13d | [Code](v13d_rim.py) · [Notebook](notebooks/v13d_rim.ipynb) | Recover frozen play and shorten some rim shots | Gravity Golf only, 10 / 7 holes at 10 min | Not submitted |
| v13e | [Code](v13e_rim_search.py) · [Notebook](notebooks/v13e_rim_search.ipynb) | Vary inward and sideways impulses after repeated failures | Gravity Golf only, 16 / 7 holes at 10 min | Not submitted |
| v13f | [Code](v13f_contact.py) · [Notebook](notebooks/v13f_contact.ipynb) | Check motion between observations and adjust shots on small rims | Gravity Golf 16 / 8 twice at ten minutes | Not submitted |
| v14 | [Code](v14_line.py) · [Notebook](notebooks/v14_line.ipynb) | Plan horizontal dodges and healing pickups | Off Line 432 / 432 at ten minutes | Not submitted |
| v14b | [Code](v14b_speed.py) · [Notebook](notebooks/v14b_speed.ipynb) | Adapt to faster falling blocks | Off Line 1,252 / 1,251 at ten minutes | Not submitted |
| v15 | [Code](v15_bounce.py) | Track platforms and move the pointer each frame | Falling Down 0 / 0 at 2m | Not submitted |
| v15b | [Code](v15b_launch.py) · [Notebook](notebooks/v15b_launch.ipynb) | Click to launch and relaunch | Falling Down 99 / 22 at 2m and 10m | Not submitted |
| v15c | [Code](v15c_edge.py) | Start crossings before scrolling stops | Falling Down 93 / 8 at 2m | Not submitted |
| v15d | [Code](v15d_delay.py) | Delay turns and alternate with centre steering | Falling Down 99 / 22 at 2m | Not submitted |
| v15e | [Code](v15e_cross.py) · [Notebook](notebooks/v15e_cross.ipynb) | Keep the target through the next scroll | Falling Down 99 / 71 at 2m and 10m | Not submitted |
| v16 | [Code](v16_centered.py) · [Notebook](notebooks/v16_centered.ipynb) | Locate the centred Jam Off Line board and reuse v14b timing | 14,521 / 12,277 at ten minutes | Not submitted |
| v17 | [Code](v17_patrol.py) | Lead red ships, fire continuously and dodge blue shots | Asteroid Capitalist 3270 / 3390 at ten minutes | Not submitted |
| v17b | [Code](v17b_clearance.py) | Avoid crossing hulls too | Asteroid Capitalist 3390 / 7750 at ten minutes | Not submitted |
| v17c | [Code](v17c_drift.py) | Model drift through three future moves | Asteroid Capitalist 3190 / 4170 at ten minutes | Not submitted |
| v17d | [Code](v17d_pickups.py) | Collect pickups and aim at the large ship | Asteroid Capitalist 4660 / 4200 at ten minutes | Not submitted |
| v17e | [Code](v17e_intercept.py) | Skip distant pickups and forecast the large ship’s oscillation | Asteroid Capitalist 4730 / 4780 at ten minutes | Not submitted |
| v17f | [Code](v17f_flank.py) · [Notebook](notebooks/v17f_flank.ipynb) | Hold a flank until threatened | Asteroid Capitalist 8290 / 8370 at ten minutes | Not submitted |
| v18 | [Code](v18_trails.py) | Forecast moving heads and plan around trails | Stay Off the Line 37986 / 12246 at 10.0m | Not submitted |
| v18b | [Code](v18b_phase.py) · [Notebook](notebooks/v18b_phase.ipynb) | Release before each tap to align position feedback | Stay Off the Line 20955 / 18902 at 10.0m | Not submitted |
| v19 | [Code](v19_throttle.py) | Hold reverse only | Lovely Drive 87 / 76 at 10.0m | Not submitted |
| v19b | [Code](v19b_stripe.py) | Steer from the stripe at moderate speed | Lovely Drive 508 / 1094 at 10.0m | Not submitted |
| v19c | [Code](v19c_cruise.py) | Extend acceleration to 400 frames | Lovely Drive 249 / 442 at 2.0m | Not submitted |
| v19d | [Code](v19d_centre.py) | Correct earlier at 320 frames of acceleration | Lovely Drive 504 / 1916 at 10.0m | Not submitted |
| v19e | [Code](v19e_bends.py) | Compensate for queued turns and add steering on bends | Lovely Drive 645 / 1916 at 10.0m | Not submitted |
| v19f | [Code](v19f_pair.py) · [Notebook](notebooks/v19f_pair.ipynb) | Press and release matching steering keys together | Lovely Drive 1916 / 1916 at 10.0m | Not submitted |
| v20 | [Code](v20_island.py) | Explore an island using visible tile categories | Ranger Down 12 / 6 at 2.0m | Not submitted |
| v20b | [Code](v20b_map.py) | Check scrolling before changing position and leave empty ruins | Ranger Down 27 / 16 at 10.0m | Not submitted |
| v20c | [Code](v20c_relocate.py) | Clear stale maps after restarts or prolonged stalls | Ranger Down 26 / 16 at 10.0m | Not submitted |
| v20d | [Code](v20d_frontier.py) · [Notebook](notebooks/v20d_frontier.ipynb) | Prefer unexplored surroundings and allow up to twelve searches per ruin | Ranger Down 26 / 31 at 10.0m | Not submitted |
| v20e | [Code](v20e_scroll.py) · [Notebook](notebooks/v20e_scroll.ipynb) | Check scroll after prompts. Keep v20d | Ranger Down 26 / 31 / 24 at 10m | Not submitted |
| v21 | [Code](v21_strip.py) | Scan every two seconds and resume thrust | Tir 5 / 4 at 2.0m | Not submitted |
| v21b | [Code](v21b_detour.py) | Visit visible objects to either side and return | Tir 6 / 5 at 2.0m | Not submitted |
| v21c | [Code](v21c_stars.py) · [Notebook](notebooks/v21c_stars.ipynb) | Stop the regular scans on a blank sky | Tir 311 / 16 at 10.0m | Not submitted |
| v21d | [Code](v21d_survey.py) · [Notebook](notebooks/v21d_survey.ipynb) | Use one scan per detour and check for stars before resuming regular scans | Tir 319 / 20 at 10.0m | Not submitted |
| v22 | [Code](v22_outline.py) | Pair pieces by bounding box and outline | Shapeblocks 630 / 630 at 2.0m | Not submitted |
| v22b | [Code](v22b_grid.py) | Infer the grid and compare cell silhouettes | Shapeblocks 3330 / 3051 at 2.0m | Not submitted |
| v22c | [Code](v22c_fast.py) | Try two frames per drag with tighter flatness checks | Shapeblocks 0 / 0 at 2.0m | Not submitted |
| v22d | [Code](v22d_cells.py) · [Notebook](notebooks/v22d_cells.ipynb) | Restore three frames and keep tighter flatness checks | Shapeblocks 6309 / 8919 at 10.0m | Not submitted |
| v22e | [Code](v22e_texture.py) · [Notebook](notebooks/v22e_texture.ipynb) | Reject repeated background colours on every board | Shapeblocks 3636 / 3492 at 2.0m | Not submitted |
| v22f | [Code](v22f_cleanup.py) · [Notebook](notebooks/v22f_cleanup.ipynb) | Apply the background check only near the end of a level | Shapeblocks 11331 / 10089 at 10.0m | Not submitted |
| v22g | [Code](v22g_edges.py) · [Notebook](notebooks/v22g_edges.ipynb) | Use edge colour differences for narrow pieces | Shapeblocks 20250 / 23481 at 10.0m | Not submitted |
| v22h | [Code](v22h_adaptive.py) · [Notebook](notebooks/v22h_adaptive.ipynb) | Scale the cleanup threshold with the grid size | Shapeblocks 24336 / 24759 at 10.0m | Not submitted |
| v23 | [Code](v23_orbits.py) · [Notebook](notebooks/v23_orbits.ipynb) | Project circular encounters and switch to the safer track | Hyperspace 46 / 40 at 10.0m | Not submitted |
| v23b | [Code](v23b_plan.py) | Plan both tracks and act on the first frame | Hyperspace 8 / 17 at 2.0m | Not submitted |
| v23c | [Code](v23c_window.py) · [Notebook](notebooks/v23c_window.ipynb) | Trigger a planned switch within the next five frames | Hyperspace 35 / 18 at 10.0m | Not submitted |
| v24 | [Code](v24_balanced.py) | Choose the largest immediate territory gain for both sides | Domination 2m 48 / 58 and Domination 10m 48 / 58 | Not submitted |
| v24b | [Code](v24b_share.py) · [Notebook](notebooks/v24b_share.ipynb) | Cooperate to maximize player one’s territory | Domination 2m 100 / 100 and Domination 10m 100 / 100 | Not submitted |
| v25 | [Code](v25_shop.py) | Buy the first enabled shop upgrade | The Rainbow Is Right There 2m 38 / 39 | Not submitted |
| v25b | [Code](v25b_income.py) | Plan income purchases using a single marker line | The Rainbow Is Right There 2m 42 / 41 | Not submitted |
| v25c | [Code](v25c_pennants.py) | Search a taller strip for pink upgrade markers | The Rainbow Is Right There 10m 1193 / 1186 | Not submitted |
| v25d | [Code](v25d_combined.py) · [Notebook](notebooks/v25d_combined.ipynb) | Combine v24b and v25c for saved-screen checks only | Saved observations only | Not submitted |
| v25e | [Code](v25e_colour.py) | Read all three marker colours before buying | The Rainbow Is Right There 2m 42 / 41 and The Rainbow Is Right There 10m 5339 / 5284 | Not submitted |
| v25f | [Code](v25f_team.py) · [Notebook](notebooks/v25f_team.ipynb) | Combine v24b and v25e with the v23 fallback | Domination 10m 100 / 100 and The Rainbow Is Right There 10m 5339 / 5284 | Not submitted |
| v26 | [Code](v26_chase.py) | Track the cat, cheese and dogs and predict two steering moves | Nine Lives 2m 22 / 19 and Nine Lives 10m 50 / 70 | Not submitted |
| v27 | [Code](v27_shelves.py) | Read the moving shelf and plan five safe landings | Super Bunny 2m 13500 / 13500 and Super Bunny 10m 13500 / 13500 | Not submitted |
| v27b | [Code](v27b_team.py) · [Notebook](notebooks/v27b_team.ipynb) | Combine the shelf planner with Nine Lives and v25f | Nine Lives 10m 50 / 70 and Super Bunny 10m 13500 / 13500 | Not submitted |
| v28 | [Code](v28_beach.py) | Read word widths and match shorts, shirt and hair in the flat view | Lost Parents 2m 17 / 24 | Not submitted |
| v28b | [Code](v28b_water.py) · [Notebook](notebooks/v28b_water.ipynb) | Adjust for underwater colors, beach position and conflicting clothing | Lost Parents 2m 33 / 30 and Lost Parents 10m 47 / 45 | Not submitted |
| v29 | [Code](v29_intercept.py) · [Notebook](notebooks/v29_intercept.ipynb) | Push the attacker off the wall, intercept successive waves and guard the spawn lane | Protect the Base 2m 54 / 54 and Protect the Base 10m 294 / 294 | Not submitted |
| v30 | [Code](v30_shelter.py) · [Notebook](notebooks/v30_shelter.ipynb) | Detect Start and move into submerged cover for the timed waves | Space Invaders Reimagined 10m 5 / 5 | Not submitted |
| v31 | [Code](v31_dungeon.py) | Time one-button jumps from each visible room hint | Theos Escape 2m 3 / 3 | Not submitted |
| v31b | [Code](v31b_vault.py) · [Notebook](notebooks/v31b_vault.ipynb) | Shorten the routes through the first ten rooms | Theos Escape 10m 10 / 10 | Not submitted |
| v32 | [Code](v32_patrol.py) · [Notebook](notebooks/v32_patrol.ipynb) | Verify both movement arrows and walk a three-row patrol | Rogue Reversal 2m 1196 / 1196 and Rogue Reversal 10m 5996 / 5996 | Not submitted |
| v33 | [Code](v33_paddles.py) · [Notebook](notebooks/v33_paddles.ipynb) | Project edge crossings and steer paired paddles away while boosting | Backout 2m 4158 / 1784 and Backout 10m 4158 / 6142 | Not submitted |
| v34 | [Code](v34_mine.py) | Prioritize green bot blocks | Cavebots 2m HUD span 118.8 / 118.8 s (unscored) | Not submitted |
| v34b | [Code](v34b_power.py) | Build the generator early | Cavebots 2m HUD span 118.8 / 118.8 s (unscored) | Not submitted |
| v34c | [Code](v34c_defend.py) · [Notebook](notebooks/v34c_defend.ipynb) | Mine iron for defenses and retreat the Core | Cavebots 10m HUD span 598.8 / 598.8 s (unscored) | Not submitted |
| v35 | [Code](v35_dodge.py) | Track falling silhouettes and plan reachable gaps | No accepted pair | Not submitted |
| v35b | [Code](v35b_edge.py) | Use color contrast for player position and favor the right edge | Dodge That Shit 2m 13.9 / 61.8 | Not submitted |
| v35c | [Code](v35c_retry.py) · [Notebook](notebooks/v35c_retry.ipynb) | Alternate edges and clearance on retries | Dodge That Shit 2m 63.9 / 61.8 | Not submitted |
| v35d | [Code](v35d_release.py) · [Notebook](notebooks/v35d_release.ipynb) | Release stalled movement after a reload | Dodge That Shit 10m 64 / 99.3 | Not submitted |
| v36 | [Code](v36_cut.py) | Draft prompted cuts and delayed teleport, inspected offline only | No accepted pair | Not submitted |
| v36b | [Code](v36b_junction.py) | Teleport as soon as controls unlock and reverse below the right server | No accepted pair | Not submitted |
| v36c | [Code](v36c_lane.py) | Bracket the horizontal server on the third stage | No accepted pair | Not submitted |
| v36d | [Code](v36d_wave.py) | Postpone later teleports to match the first wave | No accepted pair | Not submitted |
| v36e | [Code](v36e_cross.py) | Shorten the approach to avoid mining the server | No accepted pair | Not submitted |
| v36f | [Code](v36f_pulse.py) · [Notebook](notebooks/v36f_pulse.ipynb) | Pulse the first bomb for two frames on late stages | No accepted pair | Not submitted |
| v36g | [Code](v36g_recover.py) · [Notebook](notebooks/v36g_recover.ipynb) | Recover from hidden prompts and let the loss panel settle | Captain Katamov 2m 8900 / 6000 | Not submitted |
| v36h | [Code](v36h_bend.py) · [Notebook](notebooks/v36h_bend.ipynb) | Turn back at the last bend to avoid the first virus spawn | Captain Katamov 10m 8900 / 8900 | Not submitted |
| v36i | [Code](v36i_corridor.py) · [Notebook](notebooks/v36i_corridor.ipynb) | Cut both user groups on level two and trap two possible spawns on level five | Captain Katamov 2m 6000 / 6000 | Not submitted |
| v36j | [Code](v36j_finish.py) · [Notebook](notebooks/v36j_finish.ipynb) | Hold the victory screen after checking the banner and trailing zeros | Captain Katamov 10m 13000 / 13000 | Not submitted |
| v36k | [Code](v36k_perfect.py) · [Notebook](notebooks/v36k_perfect.ipynb) | Verify the thousands digit before holding the perfect finish | Captain Katamov 2m 6000 / 6000 and Captain Katamov 10m 13000 / 13000 | Not submitted |
| v37 | [Code](v37_intercept.py) | Estimate range and lead red ships | Diagnostic only | Not submitted |
| v37b | [Code](v37b_hull.py) | Exclude the gold scoreboard and small tree trunks | Diagnostic only | Not submitted |
| v37c | [Code](v37c_saved.py) | Rejected. Title animation falsely detected as a victory | Diagnostic only | Not submitted |
| v37d | [Code](v37d_rescue.py) · [Notebook](notebooks/v37d_rescue.ipynb) | Require prior gameplay and two lines of victory text | Diagnostic only | Not submitted |
| v38 | [Code](v38_probe.py) · [Notebook](notebooks/v38_probe.ipynb) | Track meteors and project nine routes with delayed steering and drift | Far From Ground Control 2m 1433 / 1433 and 10m 7194 / 7194 | Not submitted |

Every iteration is a numbered `vN_<name>.py` agent file in this folder plus its submission notebook in `notebooks/`. Scores are logged in `results.csv`.
## Does two-minute screening preserve the agent ranking?

The random agent ran the same four development games, both seeds, sequentially for ten minutes. Seven episodes passed validation. Asteroid Capitalist seed B exhausted the three retries at a final speed of 0.915x. The comparison below uses the identical seven game/seed pairs for both agents at both durations. Seeds are averaged within game, then each of the four games receives equal weight.

| Score on common valid pairs | Random | Explorer |
|---|---:|---:|
| Saved standalone two-minute runs | 0.2015 | 0.3598 |
| Minute two inside the ten-minute runs | 0.4513 | 0.3694 |
| Final ten-minute scores | 0.5941 | 0.6328 |

Explorer leads in both standalone benchmarks. Its lead shrinks from 0.1583 to 0.0387. At ten minutes it leads on Asteroid Capitalist, Roads and Terraform; both agents reach the score ceiling on Super Section. The early checkpoint in the same long episodes ranks random first, so two-minute screening alone is unreliable here. The random agent seeds its RNG at construction and carries it across games. The calibration suite and the four-game suite have different game histories even with matching game seeds.

Across all eight planned pairs, the explorer ten-minute mean is 0.6328. The missing random score would need to exceed about 0.362 to reverse the full ranking. The matched comparison above excludes that episode.


## V2 development result (2026-12-12)

Both agents played all 41 DEV games on two seeds, one suite at a time. Each had 70 valid episodes out of 82 under the existing retry cap. Comparison used 44 scored pairs across 22 games. The three scored host samples averaged 0.0370 for explorer and 0.0400 for v2. The 19 scored jam games averaged 0.3256 and 0.3589. The equal-game mean difference was +0.0291, with a paired 95% interval from −0.0834 to +0.1416. Seven games improved, seven declined and eight tied. Lovely Drive gained 1.0000; removing it changes the mean difference to approximately −0.0171. Boing Kat lost 0.393 and Gauntlet 13C lost 0.250. The current explorer remains the comparison baseline. The ten-minute confirmation condition was unmet.

The input change was motivated by the existing explorer's repetitive menu actions on quiet boards. Participants reported false restart detections in slow games and large score spreads on repeat public runs. Another traced the next-grid response budget to approximately 99–199 ms depending on handout timing. These are participant observations. Our policy continues to use the supplied brief, frames and action history. [Restart experiments](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295) · [Repeated public runs](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766900) · [Latency measurements](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762744) · [Original CPU explorer](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761740)


## V3 trace findings and development result

Both Lovely Drive v2 traces show an S tap followed by sustained throttle inputs before the first point. The first points arrived at 79.2 and 57.2 seconds on seeds A and B. The original explorer scored zero twice. In Boing Kat, v2 made 93 Space presses per seed versus 35 for the explorer, and its raw best fell from 178 to 38. In Gauntlet, v2 replaced Enter with a movement input at 1.2 seconds on seed A. These are observed action sequences; timing and later policy choices also affect the outcome.

V3 builds on the original explorer. It waits for 27 consecutive quiet observations before adding a probe, spaces probes nine quiet observations apart, and prioritizes a key the controls explicitly say to hold. Across 41 development games and two seeds, 70 of 82 episodes passed validation. Ten failed the speed cutoff after retries and two lacked a reader. There were 43 common scored game/seed pairs with the saved original explorer; Blarglike contributed seed A only. Averaging within game first, the scores were 0.3457 for v3 and 0.2863 for explorer. The mean gain was +0.0594 (paired 95% interval −0.0367 to +0.1555), with four wins, one loss and 17 ties. Removing Lovely Drive gave +0.0146 over 21 games. V3 matched the explorer on Boing Kat, Gauntlet and Reverse Ground Battle. The original explorer remains the baseline and the ten-minute gate stayed closed. [Per-episode results](v3_dev_comparison.csv)


## V4 pointer-only screen

The original explorer scored zero on both seeds of Petty Kingdoms and Rogue Reversal. V4 changes recovery for explicitly mouse-only controls. It compares downsampled frames and favors untried button-like regions, then covers a grid. The six two-minute episodes passed validation. Petty Kingdoms received 199–200 recovery clicks per episode across 52 distinct positions. Rogue Reversal received 200 across 49 positions. Each game's recovery detector recognized one layout per seed and both readers stayed at zero. Roads, the regression check, scored 0.5218 and 0.5213 versus 0.4902 and 0.5000 for the original explorer. The improvement came entirely from Roads, so the screen ended before the full development suite. [Paired scores and click counts](v4_screen_comparison.csv)


## V5 visual Start button screen

The original explorer, v5 and v5b used matching two-minute development seeds. The first v5 detector grouped pixels by colour to find filled buttons. It missed Start twice. V5b detects text lines with Canny edges and horizontal morphological closing, then tries the centres of distinct regions. It activates only when the brief mentions clicking Start, Play or New Game and the ordinary opener has encountered sustained stillness. It uses pixels and the brief. It does not read the DOM, use fixed click coordinates or recognize the word by OCR.

On both Petty Kingdoms seeds v5b clicked (877, 444) at 7.4 seconds, inside the independently measured Start bounds. Both readers reached one region by 8 seconds. Raw bests reached 10 and 6, compared with zero twice for the original explorer and v5. The frozen reference of two regions caps both v5b scores at 1.0. Roads matched the original explorer exactly at 898 and 916 raw. All four final episodes passed. The targeted screen establishes button acquisition on this game; selecting the method using this same screen limits what it says about new games. [Screen results](v5_screen_comparison.csv)


### Rogue Reversal benchmark correction

The local harness serves the pinned entry HTML with its stylesheet link pointing at the supplied `css/game.css`. The original dataset stays intact. Inside the lockstep harness, Forward rendered at 64 by 64 pixels and a diagnostic click increased the raw reader value to one. Runs on this rendering carry the asset revision `stylesheet-v2`. The comparison gate pairs only matching revisions and resume checks reject mixed builds.

Two-minute baselines ran sequentially following the original seed schedule. Idle seed A scored zero at 0.999x speed. Random scored four on both seeds at 0.989x and 0.985x. Explorer reached 28 and 29 raw on its final attempts; speeds of 0.946x and 0.947x missed the 0.95x cutoff after three retries per seed. Those observations are excluded from calibration. The corrected floor is zero and the reference is eight, twice the valid random peak. All other registry entries and the DEV/HOLDOUT assignment are preserved. [Corrected baseline measurements](gga_eval/rogue_reversal_stylesheet_v2.csv)


## V5b full development comparison, 13 December 2026

The original explorer ran first, then v5b. Both played 41 development games with seeds A and B at two minutes per episode using the corrected Rogue Reversal build. After up to three retries, 68 of 82 explorer episodes and 65 of 82 v5b episodes passed validation. The frozen scales and common valid seeds gave 41 scored pairs across 21 games. Blarglike contributed one seed. [All episode scores, render speeds and text-target clicks](v5b_dev_comparison.csv)

Averaging matched seeds within each game first gave explorer 0.2896 and v5b 0.3681. The paired gain was +0.0785, with a 95% t interval of −0.0264 to +0.1835. Four games improved, two declined and 15 tied. Restricting to the 20 games with both seeds gave 0.3039 vs 0.3864. Excluding Petty Kingdoms alone reduced the gain to +0.0325.

The new text-target action appeared on two scored games, Petty Kingdoms (+1.0000) and Radius Raid (+0.1875). Bridge the Gap and Fat Kids Trampoline also improved without using that action, so the total difference includes variation unrelated to the new clicks. Roads tied on both seeds. The confidence interval includes zero, so the original explorer remains the baseline and ten-minute confirmation was skipped.


## V6 full development comparison, 14 December 2026

V5b logged 29 Space taps per seed on Lovely Drive while the brief called for a held throttle. Lost Parents used “Let's start!” and never triggered the original menu pattern. Ranger Down asked for a key release for each move, yet the explorer mostly sent held sequences. All three games scored zero on both v5b seeds. V6 extends v5b to recognize intervening words in click instructions, try a 500 ms hold after sustained stillness and release movement keys after 150 ms when the controls describe release events.

The original explorer ran first and v6 second on all 41 DEV games with seeds A and B, two minutes each. The validity gate accepted 70 and 68 episodes respectively after retries. The paired comparison covered 44 scored episodes per agent across 22 games. Explorer averaged 0.2837 and v6 averaged 0.3984. The mean gain of +0.1147 had a paired 95% interval of −0.0148 to +0.2442. Six games improved, 16 tied and none fell. The interval includes zero, so the ten-minute confirmation condition was unmet.

Lovely Drive reached 19 and 21 raw, Petty Kingdoms reached 10 and 6, and the normalized scores for both games reached the ceiling twice. Excluding those games, the remaining 20 averaged 0.3121 vs 0.3382 (+0.0262). Bridge the Gap and Stay Off the Line improved without any new action firing, which limits attribution. Lost Parents reached raw values of 1 and 4 but lacks a reference. Ranger Down stayed at zero despite 99 and 101 explicit releases. [Episode scores and action counts](v6_dev_comparison.csv)

## V7 delayed feedback

The [seven-game test](v7_screen_comparison.csv) averaged 0.6263 vs 0.5047 for v6. Reused these 14 episodes in [full DEV](v7_dev_comparison.csv), finishing all 82 episodes sequentially. After retries 68 passed validation, with 44 calibrated pairs across 22 games. We compared the same seed and asset revision with saved v6 and explorer runs. No holdout games were used.

The paired gain over v6 was +0.0557 (95% interval −0.0163 to +0.1277, 7 wins, 6 ties and 9 losses). The gain over the original explorer was +0.1704 (+0.0248 to +0.3160). Ranger Down and Bridge the Gap improved on both seeds. Boing Kat fell by 0.1489 on both. The cooldown never activated in the saved DEV runs, so the improvement cannot be credited to avoiding repeated actions. Delayed feedback and shorter pauses after releases changed together. The [standalone notebook](notebooks/v7_action_memory.ipynb) bundles the inherited classes.

The [ten-minute comparison](v7_10m_comparison.csv) replayed the original seven games with both seeds and both agents sequentially. All 28 final episodes passed after one v6 retry. With the same two-minute calibration, v7 averaged 0.7649 vs 0.8502 for v6 (difference −0.0853, 95% interval −0.3168 to +0.1462). V7 gained on Ranger Down and Bridge the Gap, lost on Fat Kids Trampoline and Roads, and tied on three capped games. Only Ranger Down seed B logged cooldown decisions (14). Retain v6. This targeted subset overlaps DEV and does not estimate holdout performance.

## V8 control filtering and vision

[Control-only results](v8a_screen_2m.csv) and [vision results](v8b_screen_2m.csv) cover both seeds on seven DEV games, two minutes per episode. All 28 passed the validity checks. Paired gains over saved v6 were +0.0826 (95% interval −0.1056 to +0.2708) and +0.1115 (−0.2187 to +0.4417). V8b gained 0.0290 over v8a (−0.2082 to +0.2661). The smoke test for the [v8a notebook](notebooks/v8a_control_filter.ipynb) validated 1,680 actions. V8b requires a local Ollama server with qwen3-vl:2b and cannot run unchanged on Kaggle.

Qwen returned 157 plans with median latency 1.727 s. The agent applied 83, rejected 61 incompatible replies and nine changed scenes, and saw four abstentions. Both candidates improved Fat Kids Trampoline on seed A. V8b improved Roads on both seeds but scored 1 twice in Petty Kingdoms vs 10 and 6 for v6.

### Full DEV results, 16 December 2026

The [v8a comparison](v8a_dev_2m.csv) and [v8b comparison](v8b_dev_2m.csv) each contain 82 unique episodes across 41 games. We resumed the 14 saved episodes per agent, ran the remaining 68 sequentially and retried failed units 52 times in total for v8a and 57 for v8b. Each agent retained 64 valid episodes. Sixteen fell below 0.95 speed after retries and two lacked readers. Of the 64 valid episodes, 40 had calibrated scores. The same 20 games and two seeds were scored by all three agents. The matched v6 mean differs from its original 22-game mean because Blarglike and Sopwith Back were excluded.

| Agent | Seed A | Seed B | Mean | Difference from v6 | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| v6 | 0.4100 | 0.4591 | 0.4346 | 0 | |
| v8a | 0.4297 | 0.4321 | 0.4309 | −0.0037 | −0.0817 to +0.0744 |
| v8b | 0.4510 | 0.3909 | 0.4210 | −0.0136 | −0.1401 to +0.1129 |

V8b averaged 0.0099 below v8a (95% interval −0.0949 to +0.0750). Across the 82 retained episode logs, 510 of 1,076 replies were applied, with median reply latency 1.73 s. On Super Section both agents filtered out Space, required to start as well as restart. Neither version sent Space in either seed. On Terraform, v8b applied 33 suggestions and scored zero twice. On Petty Kingdoms 19 of 24 applied suggestions were the same click. These traces motivate testing context-aware key handling and repeated-click suppression separately. Neither candidate beat v6 on the paired mean, so no ten-minute runs were triggered. Retain v6. Holdout unchanged.

## V9a control roles

The [CPU notebook](notebooks/v9a_control_roles.ipynb) bundles v6 and the revised parser. Both script and notebook passed 1,680 synthetic actions each. Controls are parsed separately from the goal. Negated mouse and keyboard input, unavailable directional controls, player numbers and time quantities are filtered. A key that starts and restarts a game stays available.

The [revised seven-game screen](v9a_screen_2m.csv) retained six games after retries. Super Section failed the speed cutoff on both seeds, even though the agent sent Space and avoided mouse clicks. V9a averaged 0.6115 vs 0.5742 for v6 on the remaining six. The [full DEV comparison](v9a_dev_2m.csv) included these same runs. Both seeds were attempted sequentially on 41 games. Of 82 episodes, 16 stayed below 0.95 speed, two had no reader, and 40 of the 64 validated episodes had a calibrated paired score. This comparison excludes Super Section and Sopwith Back from the original 22 scored games.

V9a averaged 0.4085 vs v6 0.4132, a paired change of −0.0047 (95% interval −0.0437 to +0.0342). Four games improved, seven fell and nine tied. Fat Kids Trampoline gained on both seeds, while Jam Off Line, Terraform and Roads lost on both. Keep v6. No ten-minute confirmation, v9b, holdout or submission.

## V9b menu advice

V9a did not beat v6 on full DEV, so this experiment isolates menu assistance on top of v6. It uses the local Ollama model qwen3-vl:2b. It cannot run unchanged on Kaggle. The first structured-choice prompt yielded no usable actions on nine saved seed B screens. The revised version transcribes text, checks a list derived from the brief and re-reads a crop for clicks. It proposed four actions on those same screens. These were tuning examples. Synthetic checks covered 1,680 decisions plus stale replies, screen changes, action application and repeated suggestions.

The [two-minute screen](v9b_screen_2m.csv) validated 14 of 14 episodes, one at a time. Seven games, both seeds and asset revisions matched the saved v6 runs. V9b scored 0.4840 vs 0.5536 for v6, a paired change of −0.0696 (95% interval −0.2554 to +0.1162). One game improved, four fell and two tied. The only win, Bridge the Gap, had no model intervention. Of 17 replies, seven were used, nine declined to suggest an action and one arrived after a scene change. Median latency was 1.534 seconds. Keep v6. No full DEV, ten-minute runs, holdout or submission for v9b.

## V10a visual tracking

The CPU agent follows up to 48 corners, removes common movement and measures the change in local motion after an acknowledged input. A small bonus requires a positive explorer reward and three responses above 0.35 pixels among the last five for that action. The agent reads no game score.

| Paired experiment | Scored games | v6 | v10a | Difference and 95% interval |
|---|---:|---:|---:|---:|
| [Seven games, two minutes](v10a_screen_2m.csv) | 6 | 0.5499 | 0.5707 | +0.0208 [−0.0327, +0.0743] |
| [Full DEV, two minutes](v10a_dev_2m.csv) | 22 | 0.4017 | 0.4035 | +0.0019 [−0.0325, +0.0362] |
| [Seven games, ten minutes](v10a_screen_10m.csv) | 6 | 0.9086 | 0.7844 | −0.1242 [−0.3272, +0.0788] |

Each game has equal weight after averaging matched seeds and asset revisions. Differences use unrounded means. The seven include Gravity Golf for diagnostics only. It matched v6 at raw 1 and 0 at both durations. The [action audit](v10a_control_audit.csv) counts measured sequences and individual threshold crossings before the consistency test. No bonuses fired in the initial screen.

Full DEV reused the first 14 episodes. Of 82 episodes, 67 passed validation, two lacked readers and 13 remained slow after three retries each. Calibration and matching left 43 pairs. Two games improved, four declined and 16 tied. V10a issued 136 bonuses across 48,361 decisions. Median decision time was 2.7 ms.

The positive mean triggered longer testing despite the uncertain result. We reused five games from v6 and ran both seeds on Gravity Golf and Super Section. All 14 v10a long runs passed. Among 121 bonuses, 68 occurred on Fat Kids Trampoline, which lost 0.5 on each seed. Bridge the Gap lost 0.125 on average and Roads lost 0.1204. Three scored games tied. Keep v6. V10b remains unbuilt. Holdout and Kaggle submissions unchanged.

## V10b timed pointer

The controls brief routes growth and aiming tasks to native-resolution image processing. For growth, find two aligned supports and a colored marker. Check the target twice, measure from the facing edge, schedule press and release together, and refine pixels per frame from the vertical segment while held. The initial rate of 2% of image height per frame came from a short DEV probe. For aiming, wait for an isolated stationary ball and a marked rim, then vary duration with distance and retries. The game ID and score reader are never used for decisions.

| Paired experiment | Scored games | v6 | v10b | Difference and 95% interval |
|---|---:|---:|---:|---:|
| [Seven games, two minutes](v10b_screen_2m.csv) | 6 | 0.5499 | 0.6749 | +0.1250 [−0.1960, +0.4460] |
| [Full DEV, two minutes](v10b_dev_2m.csv) | 22 | 0.4017 | 0.4217 | +0.0200 [−0.0551, +0.0951] |
| [Seven games, ten minutes](v10b_screen_10m.csv) | 6 | 0.9086 | 0.8253 | −0.0833 [−0.4414, +0.2747] |

Runs were sequential with seeds A and B against saved v6 episodes matched by game, seed and asset revision. Full DEV reused the initial 14 episodes. Of 82 episodes, 67 passed validation, two lacked readers and 13 stayed slow after retries. Calibration and matching left 43 paired episodes over 22 games. Count each game equally. One improved, 19 tied, Stay Off the Line and Terraform fell. Neither decline involved a timed gesture.

At two minutes Bridge the Gap rose from 0 and 2 to 26 and 45. It reached the local ceiling of 4 at 5.2 and 6.2 seconds. At ten minutes raw scores rose from 3 and 3 to 146 and 60. The controller issued 585 gestures and took 1,224 growth measurements. Gravity Golf matched v6 at raw 1 and 0 at each duration. It has no calibrated reference and never triggered a timed shot. Transfer remains unproven.

All 14 long episodes validated. Four scored games tied. Fat Kids Trampoline fell from 4 and 5 to 1 and 1 under the v6 fallback. A separate check gave v6 and v10b identical actions on 1,296 identical saved images from seven fallback games with synthetic receipts. This sparse replay cannot establish identical live trajectories. Retain v6 as the benchmark. No holdout or submission.

The [fresh control check](v10b_trampoline_check.csv) reran v6 on Fat Kids Trampoline at ten minutes after seeing the decline. Both episodes passed and scored raw 1 and 1, matching v10b. Frame and command prefixes matched for 111 and 2,999 decisions respectively. Replacing only this game would change the v6 mean to 0.7836 and the paired difference to +0.0417. This is a post hoc sensitivity check. The original comparison remains primary.

## V11 — Roads

[Paired results](v11_roads.csv) use saved v6 runs matched by asset revision, seed and duration. Both v10b and v6 previously recorded the same distances here. The specialist activates when the controls describe dragging to shape a road or terrain. It finds the bright start or retry button, holds the mouse at mid-height, and changes height when red obstacles obstruct the vehicle. It has no access to reader scores.

| Duration | Seed | V6 metres | Fixed height | V11 metres |
|---|---|---:|---:|---:|
| 2 min | A | 898 | 1,660 | 4,758 |
| 2 min | B | 916 | 2,463 | 3,342 |
| 10 min | A | 915 | — | 4,758 |
| 10 min | B | 1,656 | — | 4,332 |

V11 reached the 1,832 m proxy ceiling in 39.2 and 24.2 seconds. Mean normalized scores rose from 0.4951 to 1.0000 at two minutes and from 0.7017 to 1.0000 at ten minutes. The fixed-height comparison kept the same menu and retry behavior. Steering improved the two-minute raw mean by 1,988.5 m over that control. All six new benchmark episodes passed validation. These are within-game results. The full DEV suite, holdout and Kaggle were untouched. The standalone notebook matched v10b actions on 144 saved observations from six other games with simulated input receipts.

## V12 and v12b — Fat Kids Trampoline

See the [game notebook](GAME_NOTES.md) for control settings, failed tests and follow-up ideas for all 41 DEV games. [Paired readings](v12_results.csv) include exploratory trials and both v6 comparisons. All trials ran sequentially. No holdout evaluation or submission.

| Version | Two-minute raw A / B | Ten-minute raw A / B | Ten-minute normalized mean |
|---|---|---|---:|
| v6 original | 0 / 1 | 4 / 5 | 1.0000 |
| v6 repeat | — | 1 / 1 | 0.2500 |
| v12 | 3 / 1 | 12 / 7 | 1.0000 |
| v12 repeat | — | 12 / 7 | 1.0000 |
| v12b | — | 12 / 7 | 1.0000 |

V12b retained the raw gains and restarted both games after the 15-player limit. It reached four points after 302.2 and 200.2 seconds. The improvement over the original v6 is visible in raw scores. The proxy already capped v6 on those runs. Repeating the same seeds checks reproducibility and supplies no independent estimate of generalization.

## V13 — Gravity Golf

[Paired trials](v13_results.csv) use completed holes as the local progress measure. There is no reference for normalization. The objective also rewards efficiency, so these counts do not establish stroke optimality. All benchmarks used one browser at a time. V6 and v10b reached 1 / 0 in both duration tests. V13 reached 4 / 3 at two minutes and 7 / 5 at ten. V13e reached 16 / 7 at ten minutes, with **16 / 7** in a separate repeat. No holdout access or Kaggle submission.

See [game notes](GAME_NOTES.md) for what worked and [trajectory data](v13_trajectory.csv) for measurements from seed A. The local evaluator now saves intermediate JPEGs after dispatch when the requested interval is shorter than the decision interval. Use --frames-every 0.05 for the supplied 20 fps stream. Missing images are never interpolated. Logs and screenshots stay in the ignored runs folder.

## V13f — Gravity Golf hole eight

The [50 ms trace](v13f_contact_trace.csv) compares the last v13e shot with the successful v13f shot on B. Empty positions indicate an aiming preview, unavailable detection or a changed layout. V13f deferred four moving-ball decisions per episode. It also changed the shot direction and power on small planets. [Both ten-minute pairs](v13_results.csv) ran B then A, one at a time, with no action errors. B progressed from 7 to 8 and A stayed at 16. The two changes were evaluated jointly. No other game, holdout or submission was run.

## V14 and V14b — Off Line

The [matched episodes](v14_results.csv) cover the 640 × 640 host sample only. V6 scored 36 / 28 at two minutes and 94 / 94 at ten. V14 scored 432 / 432 at both durations. V14b reached 642 / 642 at two minutes, then 1,252 / 1,251 at ten and 1252 / 1251 on repeat. Both seeds cleared the 781 reference. The ten-minute proxy caps at 1.0. These are single-game results. No holdout, full-suite or leaderboard measurement was made.

## V15 — Falling Down

[Matched local runs](v15_results.csv) used the unchanged Jam game. The player sprite is absent in this build. V15e uses visible platform positions, scroll and the game-over screen. It scored 99 / 71 at two and ten minutes against v6 at 7 / 8 and 8 / 8. The packaged agent repeated at 99 / 71 in ten minutes. The two-minute B reader missed a sample at 49.1 seconds during a reload, after recording 71. Both long runs passed validation. The local reference of 16 caps the proxy at 1.0. This comparison covers a single DEV game.

## V16 — Jam Off Line

The [matched runs](v16_results.csv) show a ten-minute gain over v6 from 518 / 891 to 14,521 / 12,277 raw ticks. The normalized mean rose from 0.8246 to 1.0. This is a closely related version of a known game. The ten-minute pair ran sequentially from the notebook agent. No holdout or submission.

The independent [ten-game assignment](GEMINI_GAMES.md) uses a frozen v15e control. See [prompts](GEMINI_PROMPTS.md) and the [practice notebook](notebooks/Gemini_DEV_10.ipynb). Its cells compile and all ten registrations loaded locally. No Kaggle session has been verified.

## V17 — Asteroid Capitalist

The [paired tests](v17_results.csv) used the official sample, one episode at a time. The [score history](v17_progress.csv) shows the importance of reaching the last large ship. V17f reached 8,290 / 8,370 twice, including the run with the notebook agent. V16 reached 640 / 640. Both seeds exceeded the published 5,760 reference. All 28 episodes passed the run gate. A replay matched v16 actions on 24 saved frames each from ten other games. The notebook has no new live suite, holdout or leaderboard result.

| Version | Two minutes A / B | Ten minutes A / B | Ten-minute mean proxy |
|---|---|---|---|
| v16 | — | 640 / 640 | 0.1111 |
| v17 | 2410 / 2400 | 3270 / 3390 | 0.5781 |
| v17b | 2190 / 2240 | 3390 / 7750 | 0.7943 |
| v17c | 2250 / 2270 | 3190 / 4170 | 0.6389 |
| v17d | 2610 / 2570 | 4660 / 4200 | 0.7691 |
| v17e | 2610 / 2570 | 4730 / 4780 | 0.8255 |
| v17f | 2690 / 2570 | 8290 / 8370 | 1.0000 |

## V18 — Stay Off the Line

V18b repeated 20,955 / 18,902 using the packaged agent. V17f and both specialists already hit the Jam proxy cap at ten minutes. Prefer v18b for the stronger lower peak across seeds and accurate movement prediction. V18 had the larger mean raw peak. [Validated episodes](v18_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v17f_stay_10m | 10.0 | 1456 / 2563 | 1.0000 |
| v18_trails_2m | 2.0 | 5142 / 8921 | 1.0000 |
| v18_trails_10m | 10.0 | 37986 / 12246 | 1.0000 |
| v18b_phase_2m | 2.0 | 7815 / 8905 | 1.0000 |
| v18b_phase_10m | 10.0 | 20955 / 18902 | 1.0000 |
| v18b_repeat_10m | 10.0 | 20955 / 18902 | 1.0000 |

## V19 — Lovely Drive

V19f reached 1,916 on both seeds twice. Continuous throttle alone produced 87 / 76 and v18b produced 36 / 29. All ten-minute results exceeded the low Jam reference of 2. No holdout or Kaggle run. [Validated episodes](v19_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v18b_drive_10m | 10.0 | 36 / 29 | 1.0000 |
| v19_throttle_2m | 2.0 | 87 / 55 | 1.0000 |
| v19_throttle_10m | 10.0 | 87 / 76 | 1.0000 |
| v19b_stripe_2m | 2.0 | 211 / 211 | 1.0000 |
| v19b_stripe_10m | 10.0 | 508 / 1094 | 1.0000 |
| v19c_cruise_2m | 2.0 | 249 / 442 | 1.0000 |
| v19d_centre_2m | 2.0 | 361 / 361 | 1.0000 |
| v19d_centre_10m | 10.0 | 504 / 1916 | 1.0000 |
| v19e_bends_2m | 2.0 | 361 / 361 | 1.0000 |
| v19e_bends_10m | 10.0 | 645 / 1916 | 1.0000 |
| v19f_pair_2m | 2.0 | 361 / 361 | 1.0000 |
| v19f_pair_10m | 10.0 | 1916 / 1916 | 1.0000 |
| v19f_repeat_10m | 10.0 | 1916 / 1916 | 1.0000 |

## V20 — Ranger Down

Keep v20d for its higher minimum across the two seeds. The local reader measures peak combined inventory of keys, chips and disks. The reference is 12. These are development measurements and do not establish a Kaggle gain. [Validated episodes](v20_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v19f_ranger_10m | 10.0 | 6 / 6 | 0.5000 |
| v20_island_2m | 2.0 | 12 / 6 | 0.7500 |
| v20b_map_2m | 2.0 | 12 / 10 | 0.9166 |
| v20b_map_10m | 10.0 | 27 / 16 | 1.0000 |
| v20c_relocate_2m | 2.0 | 12 / 10 | 0.9166 |
| v20c_relocate_10m | 10.0 | 26 / 16 | 1.0000 |
| v20d_frontier_2m | 2.0 | 11 / 15 | 0.9584 |
| v20d_frontier_10m | 10.0 | 26 / 31 | 1.0000 |
| v20d_repeat_10m | 10.0 | 26 / 31 | 1.0000 |

### Combined notebook check

The exported v20d agent played three games in one session for two minutes each on A, then B. All six raw scores matched the standalone runs. Lovely Drive and Ranger Down matched all 599 tool calls and parameters per episode. Stay Off the Line matched 593 on A and 595 on B. The differences occurred during starts and the approach to column 24.

A separate session ran C in reverse order. This checks another layout and order together, so it cannot isolate either effect. [Episode details](v20_mixed.csv)

| Game | A | B | C |
|---|---|---|---|
| Stay Off The Line | 7815 | 8905 | 10887 |
| Lovely Drive | 361 | 361 | 361 |
| Ranger Down | 11 | 15 | 7 |

### Ranger Down three-seed confirmation

The exported notebooks ran locally one episode at a time in C, A, B order. [All six episodes](v20e_results.csv) passed validation with zero action errors. The two-minute figures below come from the first 120 seconds of those runs.

| Version | Two-minute peak A / B / C | Ten-minute peak A / B / C | Seconds to 12 on C | Mean capped proxy |
|---|---|---|---|---|
| v20d (keep) | 11 / 15 / 7 | 26 / 31 / 27 | 164.2 | 1.0 |
| v20e | 11 / 15 / 8 | 26 / 31 / 24 | 199.2 | 1.0 |

V20e avoided a false map reset. Its early lead on C reversed over ten minutes. The local proxy ties and these three seeds alone cannot establish a general advantage.

## V21 — Tir

Keep v21d. V20d reached 1 on both seeds. The straight flight with end detection reached 311 / 16. Side trips improved this to 319 / 20. A earned one 300-point ending. The local reference is only 2. The unguarded v21 ten-minute trial is excluded because it kept collecting that bonus after the game ended. [Validated episodes](v21_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v20d_tir_10m | 10.0 | 1 / 1 | 0.5000 |
| v21_strip_2m | 2.0 | 5 / 4 | 1.0000 |
| v21b_detour_2m | 2.0 | 6 / 5 | 1.0000 |
| v21c_stars_10m | 10.0 | 311 / 16 | 1.0000 |
| v21d_survey_10m | 10.0 | 319 / 20 | 1.0000 |
| v21d_repeat_10m | 10.0 | 319 / 20 | 1.0000 |

## V22 — Shapeblocks

Keep v22h. The earlier agent never placed a piece. Both seeds were still scoring at 599.2 seconds. The first B attempt at speed 0.948 was excluded and replayed at 0.956. Shapeblocks has no calibrated reference so these are raw points only. [Validated episodes](v22_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v21d_shapes_10m | 10.0 | 0 / 0 | — |
| v22_outline_2m | 2.0 | 630 / 630 | — |
| v22b_grid_2m | 2.0 | 3330 / 3051 | — |
| v22c_fast_2m | 2.0 | 0 / 0 | — |
| v22d_cells_2m | 2.0 | 5904 / 6129 | — |
| v22d_cells_10m | 10.0 | 6309 / 8919 | — |
| v22e_texture_2m | 2.0 | 3636 / 3492 | — |
| v22f_cleanup_10m | 10.0 | 11331 / 10089 | — |
| v22g_edges_10m | 10.0 | 20250 / 23481 | — |
| v22h_adaptive_10m | 10.0 | 24336 / 24759 | — |
| v22h_repeat_10m | 10.0 | 24336 / 24759 | — |

## V23 — Hyperspace

Keep v23. Both ten-minute seeds improved over v22h. The screen counter can advance during the collision animation. In the first ten-minute v23 pair, saved active frames already showed 43 on A and 39 on B before recorded peaks of 46 and 40. There is no calibrated local reference. These are raw points. [Validated episodes](v23_results.csv)

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v22h_hyper_10m | 10.0 | 14 / 10 | — |
| v23_orbits_2m | 2.0 | 24 / 20 | — |
| v23_orbits_10m | 10.0 | 46 / 40 | — |
| v23b_plan_2m | 2.0 | 8 / 17 | — |
| v23c_window_2m | 2.0 | 32 / 13 | — |
| v23c_window_10m | 10.0 | 35 / 18 | — |
| v23_repeat_10m | 10.0 | 46 / 40 | — |

## V24 — Domination

The brief assigns both sides to the agent. The reader measures player one’s share, rounded up. V24b deliberately limits player two’s growth. The displayed 100% represents 398 of 400 cells on A and 397 on B. When both sides maximized their own immediate gain, player one scored 48% and 58%. [Validated episodes](v24_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v24_control_10m | 10 | 0 | 0 |
| v24_balanced_2m | 2 | 48 | 58 |
| v24_balanced_10m | 10 | 48 | 58 |
| v24b_share_2m | 2 | 100 | 100 |
| v24b_share_10m | 10 | 100 | 100 |
| v24_team_repeat_10m | 10 | 100 | 100 |

## V25 — The Rainbow Is Right There

The local reader counts all gold collected, including spent coins. V23 collected 156 / 157 automatically. V25e reached 5,339 / 5,284. The combined v25f notebook repeated those results and Domination’s cooperative scores. [Validated episodes](v25_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v25_control_10m | 10 | 156 | 157 |
| v25_shop_2m | 2 | 38 | 39 |
| v25b_income_2m | 2 | 42 | 41 |
| v25c_pennants_10m | 10 | 1193 | 1186 |
| v25e_colour_2m | 2 | 42 | 41 |
| v25e_colour_10m | 10 | 5339 | 5284 |
| v25f_team_10m | 10 | 5339 | 5284 |

Use [v25f_team](notebooks/v25f_team.ipynb) for the combined agent. The local wrapper uses multiple inheritance and the notebook stacks the same policies in order. Both v25d and v25f matched their components on 80 saved observations each across four games. Only v25f ran live as a combined agent. Neither practice game has a calibrated local reference.

## V26 — Nine Lives

V26 reached 50 / 70 at ten minutes against 0 / 1 for v25f. The peaks occurred at 234.2 and 353.2 seconds. Dense groups of dogs can still end a run. Scores are local raw cheese counts. [Validated episodes](v26_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v26_control_10m | 10 | 0 | 1 |
| v26_chase_2m | 2 | 22 | 19 |
| v26_chase_10m | 10 | 50 | 70 |
| v26_team_repeat_10m | 10 | 50 | 70 |

## V27 — Super Bunny

Both seeds reached the completion screen and 13,500 points from a zero baseline. The practice build starts on the last stage. Both showed the same shelf timing, so these results establish repeatability on that layout only. [Validated episodes](v27_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v27_control_10m | 10 | 0 | 0 |
| v27_shelves_2m | 2 | 13500 | 13500 |
| v27_shelves_10m | 10 | 13500 | 13500 |
| v27b_team_10m | 10 | 13500 | 13500 |

## V28 — Lost Parents

Keep v28b. The exported notebook agent peaked at **47 / 45** parents found on seeds A / B in ten minutes, up from **0 / 9** for v27b. Both pairs passed the speed and action checks. These are local raw peaks within a round. There is no calibrated reference for this game. [Validated episodes](v28_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v28_control_10m | 10 | 0 | 9 |
| v28_beach_2m | 2 | 17 | 24 |
| v28b_water_2m | 2 | 33 | 30 |
| v28b_water_10m | 10 | 47 | 45 |

## V29 — Protect the Base

Keep v29. At ten minutes the notebook export earned **294 / 294 gold** on seeds A / B versus **0 / 0** for v28b. The short test earned **54 / 54** in two minutes. All six local episodes passed the speed and action checks. There is no calibrated reference, so these are raw gold totals. [Validated episodes](v29_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v29_control_10m | 10 | 0 | 0 |
| v29_intercept_2m | 2 | 54 | 54 |
| v29_intercept_10m | 10 | 294 | 294 |

## V30 — Space Invaders Reimagined

V30 tied v29 at **wave 5 / 5** in ten minutes. The first readings of wave 5 came at 481.2 seconds on both seeds versus 493.2 / 488.2 seconds for v29. Keep the simpler two-action route for this brief. There is no normalized reference or measured score improvement. [Validated episodes](v30_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v30_control_10m | 10 | 5 | 5 |
| v30_shelter_10m | 10 | 5 | 5 |

## V31 — Theos Escape

In Theo’s Escape, the v31b notebook export reached **room index 10 / 10** versus **1 / 1** for v30 in ten minutes. V31 reached **3 / 3** in two minutes. Each result is a raw zero-based room index. The final room is index 19. [Validated episodes](v31_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v31_control_fixed_10m | 10 | 1 | 1 |
| v31_dungeon_2m | 2 | 3 | 3 |
| v31b_vault_10m | 10 | 10 | 10 |

## V32 — Rogue Reversal

V32 earned **5,996 / 5,996 steps** in ten minutes versus **143 / 143** for v31b. Both policies scored 1.0 on the local proxy because it clips at eight steps. The patrol maximizes the visible step counter and leaves the first quest unfinished. [Validated episodes](v32_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v32_control_css_10m | 10 | 143 | 143 |
| v32_patrol_css_2m | 2 | 1196 | 1196 |
| v32_patrol_css_10m | 10 | 5996 | 5996 |

## V33 — Backout

V33 reached **4,158 / 6,142** at ten minutes versus **227 / 304** for v32. The same specialist reached **4,158 / 1,784** in two minutes. These are raw peaks with no normalized reference. All six tests used the corrected reader and software renderer. [Validated episodes](v33_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v33_control_10m | 10 | 227 | 304 |
| v33_paddles_2m | 2 | 4158 | 1784 |
| v33_paddles_10m | 10 | 4158 | 6142 |

## V34 — Cavebots

Both v34c notebook runs showed a living Core at the last sampled frame, 599.6 seconds into each ten-minute episode. V33 showed **05:34** on both defeat screens. The host score reader is missing and the standard gate excludes these episodes. The table shows elapsed time between the first and last sampled resource bars in a continuous sequence. These measurements include any delay before the defeat screen and are not game scores. [Visual evidence, unscored](v34_results.csv)

| Run | Minutes | HUD seconds A | HUD seconds B |
|---|---:|---:|---:|
| v34_control_10m | 10 | 337.0 | 337.2 |
| v34_mine_2m | 2 | 118.8 | 118.8 |
| v34b_power_2m | 2 | 118.8 | 118.8 |
| v34c_defend_10m | 10 | 598.8 | 598.8 |

## V35 — Dodge That Shit

The v35d notebook export survived **64.0 / 99.3 seconds** at best in ten minutes. Both runs passed at 0.995× with zero action errors. The v34c control failed the speed gate at 0.915 / 0.901. There is no valid ten-minute control comparison or normalized reference. [Validated episodes](v35_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v35b_edge_2m | 2 | 13.9 | 61.8 |
| v35c_retry_2m | 2 | 63.9 | 61.8 |
| v35d_release_10m | 10 | 64 | 99.3 |

## V36 — Captain Katamov

The original v36 series selected v36h, since superseded by v36k. The notebook export reached 8,900 / 8,900 at ten minutes with no action errors and playback at 0.962× / 0.959×. Both seeds cleared four levels. That version stopped at level five. The only accepted two-minute pair is v36g at 8,900 / 6,000. These are raw episode peaks from different policies. The control failed the speed check, so there is no validated improvement estimate. [Validated episodes](v36_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v36g_recover_2m | 2 | 8900 | 6000 |
| v36h_bend_10m | 10 | 8900 | 8900 |

## V36i–k — Captain Katamov

Use v36k for Captain Katamov. Both ten-minute notebook runs cleared all five levels and ended at the maximum 13,000 points, up 4,100 per seed from v36h. Seed A first showed 13,000 at 196.2 s and B at 341.2 s. The victory detector confirmed the end screen at 200.4 s and 345.0 s. Playback was 0.982× / 0.971× with zero action errors. The two-minute peaks were 6,000 each, so short episodes missed both wins. [Validated episodes](v36i_results.csv)

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v36h_bend_10m | 10 | 8900 | 8900 |
| v36i_corridor_2m | 2 | 6000 | 6000 |
| v36j_finish_10m | 10 | 13000 | 13000 |
| v36k_perfect_2m | 2 | 6000 | 6000 |
| v36k_perfect_10m | 10 | 13000 | 13000 |

## V37 — Backspace Figadore

Keep v36k as the release. Candidate v37d scored 72 / 72 at two minutes and 450 / 450 at ten minutes. All three ten-minute attempts on each seed produced the same peak and final score with zero action errors. Speeds were 0.899 / 0.900, 0.880 / 0.887 and 0.887 / 0.899. All missed the 0.95 cutoff. The control also failed, so there is no accepted gain. The table shows the last attempt per folder. [Diagnostic rows](v37_diagnostics.csv)

| Trial | Minutes | Points A / B | Speed A / B | Decision |
|---|---:|---:|---:|---|
| v36k_perfect | 2 | 12 / 12 | 0.799 / 0.81 | Below speed cutoff |
| v37_intercept | 2 | 35 / 35 | 0.901 / 0.901 | Below speed cutoff |
| v37b_hull | 2 | 72 / 72 | 0.881 / 0.856 | Below speed cutoff |
| v37c_saved | 2 | 0 / 0 | 1.0 / 1.0 | Rejected false win |
| v37d_rescue | 2 | 72 / 72 | 0.89 / 0.891 | Below speed cutoff |
| v37d_rescue | 10 | 450 / 450 | 0.887 / 0.899 | Below speed cutoff |

### Backspace Figadore follow-up

Both two-minute trials used the notebook exports, seed A then B. Each pair ran twice. The table records the retries. The first speeds were 0.889 / 0.889 for v37e and 0.895 / 0.897 for v37f. Each retry reproduced the first scores with zero action errors. Neither cleared 0.95× or matched v37d's provisional 72 / 72. Both remain diagnostic and were dropped before ten minutes.

| Trial | Points A / B | Retry speed A / B |
|---|---:|---:|
| v37e_pursuit | 64 / 64 | 0.888 / 0.886 |
| v37f_track | 51 / 51 | 0.897 / 0.895 |

In v37e the ship accelerates toward distant targets once aligned, accounts for extra travel and scans in three-frame turns. In v37f it ranks ships by their predicted bearing after the pending turn, rejects more uncertain motion estimates and limits turns to three frames while continuing the previous search direction. Each test changed several things together, so the scores cannot isolate any single change.

A separate 15-second v37d diagnostic captured six Chromium FpsRateLimited events on compositor updates and 42 rate-limited refresh attempts. The first gap between capture requests was about 309 ms, compared with 50 ms per simulated frame. The other five gaps followed the same pattern. Switching Chromium modes did not eliminate the stalls. The trace identifies a capture delay but does not establish its underlying cause. The evaluator and cutoff are unchanged.

## V38 — Far From Ground Control

The exported v38 agent survived the full ten minutes in one life on both seeds. It reached 7,194 points on each, within six points of the 7,200 available before startup time. Playback was 0.997× on A and 0.955× on the B retry. The original B attempt scored the same at 0.935× and is excluded. All three attempts logged zero action errors. Keep v38 as the specialist for this game. The comparison with v36k remains provisional because no control pair passed the playback cutoff on both seeds.

A life earns about 12 points per game second. Each restart clears the live counter. The best reading therefore tracks the longest survival streak. This game has no calibrated reference in the DEV suite. The [episode ledger](v38_results.csv) records raw readings, including trials below 0.95× for troubleshooting.

| Run | Minutes | Best points A / B | Final points A / B | Speed A / B | Qualified seeds |
|---|---:|---:|---:|---:|---|
| v38_control_2m | 2 | 812 / 564 | 368 / 325 | 0.822 / 0.815 | None |
| v38_control_retry_2m | 2 | 606 / 682 | 1 / 308 | 0.834 / 0.79 | None |
| v38_probe_2m | 2 | 1433 / 1433 | 1433 / 1433 | 0.998 / 0.997 | A, B |
| v38_matched_2m | 2 | 652 / 493 | 538 / 221 | 0.52 / 0.547 | None |
| v38_probe_10m | 10 | 7194 / 7194 | 7194 / 7194 | 0.997 / 0.935 | A |
| v38_probe_retry_10m | 10 | — / 7194 | — / 7194 | — / 0.955 | B |
| v38_matched_retry_2m | 2 | 667 / 702 | 58 / 478 | 0.562 / 0.525 | None |

## V39 series — Sopwith Back

The two-minute screen compares each agent on the same game and seeds, with the same Windows timer and browser settings. On the matched setup the v38 control peaked at 200 points on A and zero on B. V39 peaked at zero on each, a paired change of −200 / 0. The earlier control reached only 0.549× playback on A and was interrupted before B. That attempt is retained in the [episode ledger](v39_results.csv) for diagnosis.

V39b added a click to give the game keyboard focus. It peaked at 1,000 / 700 on A / B, up 800 / 700 from the matched v38 control and 1,000 / 700 from v39. It ended at 400 / 0. Both episodes qualified, with zero action errors and playback of 0.984× / 0.986×.

**Keep v39b for Sopwith Back.** In the matched ten-minute runs, it peaked at 2,900 points on both seeds and ended at 2,500 on both. The control peaked at 400 / 700, giving v39b gains of 2,500 / 2,200. Both candidate episodes ran at 0.986× with zero action errors and reached the calibrated maximum of 1.0000. The control scored 0.2857 / 0.5000. These results cover two local seeds for one game.

| Agent | Minutes | Peak points A / B | Final points A / B | Playback A / B |
|---|---:|---:|---:|---:|
| v38 control | 2 | 200 / 0 | 0 / −1,200 | 0.954× / 0.950× |
| v39 | 2 | 0 / 0 | 0 / 0 | 0.998× / 0.998× |
| v39b | 2 | 1,000 / 700 | 400 / 0 | 0.984× / 0.986× |
| v38 control | 10 | 400 / 700 | −1,400 / 0 | 0.957× / 0.951× |
| v39b | 10 | 2,900 / 2,900 | 2,500 / 2,500 | 0.986× / 0.986× |

## V40 · Star Crasher

V40 clicks the cockpit controls to repair and deploy the solar panel. The local reader adds energy, fuel and parts. In the two-minute screen, v40 peaked and finished at 255 / 255 on seeds A / B. The v39b control recorded 0 / 0 and hit its wall-time limit after 43.75 / 36.65 game seconds. V40 completed both 120-second trials, but all four episodes ran below the 0.95× playback cutoff. The game has no calibrated reference. [Episode ledger](v40_results.csv)

The first ten-minute candidate run stopped on seed A after another game began running on the same machine. Its last saved trace sample was 255 at 124.2 game seconds. A separate hardware-rendering screen also stopped on A before producing an episode record. With Intel UHD hardware rendering, a fresh two-minute seed A screen reached 255 at 0.998× playback. Both ten-minute candidate runs then completed 600 game seconds, at 0.971× on A and 0.986× on B. Each peaked and finished at 255 with zero action errors. These are qualified raw readings for v40. The earlier slow v39b controls cannot establish a matched gain.


### V41 · Backspace Figadore matched input test

On Intel UHD, v37d and v41 both scored 60 on each seed and completed 120 game seconds with zero action errors. In each v41 episode the number of input sequences fell from 592 to 446, and all 599 decisions retained the control’s event and steering metadata. Playback changed from 0.835× to 0.698× on A and from 0.703× to 0.773× on B. Neither pair cleared 0.95×. V41 did not advance to ten minutes. [Episode ledger](v41_results.csv)

## V42 · Backspace Figadore 40 ms capture-recovery confirmation

Unchanged exported [v37d_rescue.py](v37d_rescue.py) (`6a1290dce0c23dbe5a50a73568f4b5040e1cc72c9c74b850d3badaf6f034976d`) completed ten minutes on both seeds at **450 / 450** peak and final points using the opt-in Windows local capture-recovery launcher [run_capture_recovery.py](gga_eval/run_capture_recovery.py) (`RECOVERY_S = 0.040`, SHA-256 `efd1409b2987c043100539e5207b33e9f6c4911150a09cc8c2048772a9e5ca33`). The launcher preserves real browser JPEGs, viewport, timestamp filter, game clock, input handling, and scoring, but changes local capture transport (software compositor, 1 ms timer, CDP screencast rearm). It does **not** establish stock-browser or Kaggle gateway playback speed. [Episode ledger](v42_results.csv)

| Configuration | Seed | Peak / Final | Game s | Episode wall s | Total wall s | Speed (`game/ep`) | Errors | Decisions matched | JPEGs byte-eq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock (archive) | A / B | 450 / 450 | 600.0 | 676.3 / 667.5 | 692.7 / 683.2 | 0.887× / 0.899× | 0 / 0 | — | — |
| 65 ms recovery | A / B | 450 / 450 | 600.0 | 625.1 / 633.3 | 641.1 / 649.7 | 0.960× / 0.947× | 0 / 0 | 2,999 / 2,999 | 599 / 600 |
| **40 ms recovery** | **A** | **450 / 450** | **600.0** | **616.3** | **634.7** | **0.973552×** | **0** | **2,999 / 2,999** | **599 / 600** |
| **40 ms recovery** | **B** | **450 / 450** | **600.0** | **624.3** | **640.5** | **0.961076×** | **0** | **2,999 / 2,999** | **599 / 600** |

The single differing JPEG on both 40 ms seeds was the initial title frame `000004.jpg` (`mean_absdiff = 0.0048`, `max_absdiff = 13`); all 599 gameplay JPEGs were byte-identical.

## Cavebots visual survival confirmation & WASM score-source audit

Static inspection of `main.wasm` (`14,311,304 B`, SHA-256 `f4b41f48dbe8b2b278db62e3baf2ef9cf39cf01282b35d2fddf9c1037243d21c`) confirmed a Go/Ebitengine WebAssembly build exporting only `run`, `resume`, `getsp`, and `mem`, with no JS/global score hooks in `index.html` or `wasm_exec.js`. Because no authentic non-pixel score reader exists in the participant kit (`has_reader = false`, `raw_best = null`), numerical qualification remains unavailable. Fresh serial ten-minute runs of `v34c_defend.py` (`v34c_confirm_10m_a/b`) reproduced `2,999 / 2,999` identical decisions per seed against archived `v34c_defend_10m` at `0.999001× / 0.992392×`, with `0` errors, live HUD/playfield updates across all three 200 s thirds, `0` post-HUD defeat modals, and Core + turret visibly alive at `599.2 s` on both seeds. [Visual audit ledger](cavebots_visual_audit.csv)
