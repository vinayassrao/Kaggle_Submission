# Play unfamiliar games with a Python agent

> **Explain like I'm 5.** Imagine someone hands you a new game. You can see the screen and try the buttons. The game keeps going while you think.

Build one player for 32 browser games. On each turn its Python method receives a picture, the instructions, and information about earlier actions. It returns one mouse or keyboard action. The evaluator plays each game for ten game minutes. Four published examples let us inspect what the player does. The private leaderboard uses different games.

## 1. Set up and play a first episode

> **Explain like I'm 5.** First make sure the playground opens. Then try moving one toy before testing a whole box.

Use PowerShell from the competition folder. Put the [competition dataset](https://www.kaggle.com/competitions/generalist-gaming-agent/data) in `data/generalist-gaming-agent/` and the [community game set](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set) in `data/gga-open-jam-games-test-set/`. Each contains its own game registry. The existing Windows virtual environment has NumPy, Pillow, SciPy, Matplotlib and Playwright. On a new machine install those packages in a virtual environment and install the Playwright Chromium browser matching the harness.

~~~powershell
Set-Location 'E:\Kaggle\Generalist Gaming Agent'
$py = 'E:\envs\kaggle\Scripts\python.exe'
$env:PLAYWRIGHT_BROWSERS_PATH = 'E:\envs\ms-playwright'
& $py gga_eval/play.py --game off_line --agent gga_eval/agents/idle.py --minutes 1
~~~

Look for status `ok` and zero refused actions. The four original one-minute smoke tests each delivered 299 decisions and 1,196 frames. The local wrapper handles Windows-specific harness setup. Keep a single browser episode running at once.

## 2. Read the scoring scale

> **Explain like I'm 5.** Earning ten coins can be easy in one game and amazing in another. Give each game its own ruler.

For the local scored games compute `(best raw value - floor) / (reference - floor)`, clipped between zero and one. Asteroid Capitalist has a zero floor and a reference of 5,760 dollars. A best value of 360 gives 0.0625 for that game. An agent observes pixels and instructions. A separate reader inside the evaluator measures the score. Reader information is reserved for evaluation.

Idle, random and explorer calibration produced 290 two-minute episodes. Of these 261 passed the validity checks. The 58-game local registry assigns 41 games to development and 17 to holdout. The usable scoring scales cover 23 and 9 respectively. A jam game's floor comes from idle play. Its reference is twice the best valid active reading provided that reading beats idle. The sample games use published references. This local proxy measures progress against a fixed yardstick. Kaggle's public score uses a different collection of games and references.

## 3. Start with v1

> **Explain like I'm 5.** Give a player a picture and a sheet of possible moves. It picks the move it thinks fits best.

The official Drex Max decision model uses pretrained weights to choose among 255 options, including keys and a click grid. The baseline takes the most likely action and uses a 1.25-second reply cadence. The real-time game can advance several decision points between replies. The v1 notebook earned **0.062 on the public leaderboard**. Its local proxy was never measured, so the project has no paired v1-to-v2 score difference.

To reproduce the notebook setup, attach the competition input and the Drex Max weights named in `notebooks/v1_drex_baseline.ipynb`. Select its GPU setup, disable internet and run the notebook. The final cell starts the inference server.

## 4. Understand the explorer and v2

> **Explain like I'm 5.** If the screen sits still, you might be at a menu. You could also be playing a board game that waits for you to move a piece.

The CPU explorer reads the controls and tries available actions. It learns which actions cause visual change or reveal unfamiliar scenes. On a quiet screen it cycles through generic menu actions. In one saved two-minute Rogue Reversal trace, the explorer sent 114 single-key presses, including 39 Enter, 38 Space and 28 R presses.

V2 inherits that explorer. Once the existing detector judges the screen static, alternate recovery attempts take a key from the parsed brief, hold it for 150 milliseconds and release it. The other attempts use the original opener sequence. Cycling through the keys lets a turn-based game receive a movement input even when it looks like a frozen menu. State resets between games. See `v2_brief_recovery.py` for the change and `gga_eval/agents/external/cpu_explorer.py` for the original.

## 5. Reproduce the development comparison

> **Explain like I'm 5.** Give both players the same games and the same starting chances. Count the differences game by game.

Run these commands one at a time. New output folders keep the original records available.

~~~powershell
& $py gga_eval/run_suite.py --agent gga_eval/agents/ext_cpu_explorer.py --games dev --minutes 2 --seeds a,b --out gga_eval/runs/repeat_explorer
& $py gga_eval/gate.py run gga_eval/runs/repeat_explorer
& $py gga_eval/run_suite.py --agent v2_brief_recovery.py --games dev --minutes 2 --seeds a,b --out gga_eval/runs/repeat_v2
& $py gga_eval/gate.py run gga_eval/runs/repeat_v2
& $py gga_eval/gate.py compare gga_eval/runs/repeat_v2 gga_eval/runs/repeat_explorer --games dev
~~~

When a validity check writes fixable pairs to `redo.txt`, repeat that agent's run command with `--resume --redo "@gga_eval/runs/<run>/redo.txt"`, then check again. Three failed retries leave a documented exclusion. The comparison uses valid common seeds within each game and then weights the games equally. In the scatter plot, a point above the diagonal favors v2. Overlapping points can represent different games or seeds.

![Matched two-minute scores](images/paired_scores.png)

In the completed test, v2 averaged **0.3154** against **0.2863** for the starting explorer on 44 valid pairs across 22 games. The paired gain was **+0.0291** with a 95% interval of **−0.0834 to +0.1416**. Seven games improved and seven declined. Lovely Drive alone gained a full point. The interval crosses zero, so the original explorer remains the comparison baseline and the conditional ten-minute confirmation was skipped.

## 6. Choose the episode length

> **Explain like I'm 5.** A player who is ahead after two minutes may be behind when the game ends.

The four-game duration study used seven common valid pairs. Explorer led random on separate two-minute runs (0.3598 versus 0.2015) and ten-minute runs (0.6328 versus 0.5941). Inside the ten-minute runs, random led at minute two. Use short runs to screen changes, and confirm a promising change at ten minutes before relying on it.

![Scores under different episode lengths](images/duration.png)

## Terms and techniques

### Observation, action and latency

> **Explain like I'm 5.** Look, decide, press a button. The time between looking and pressing matters.

An observation includes a JPEG frame, a controls brief, elapsed game time and recent actions. The harness advances 20 frames per second and schedules decisions every four frames. Latency includes image decoding and the decision itself. A late response acts on a later frame. A sequence schedules inputs, while skip allows the current program to continue.

### Downsampling and novelty

> **Explain like I'm 5.** A small black-and-white drawing can tell you whether the big picture moved.

The explorer reduces each frame to a 96 by 60 grayscale image. It measures the mean absolute pixel difference for responsiveness and hashes a coarser version for novelty. Screen motion can come from animation even when the player makes no progress. The game reader supplies an independent outcome for evaluating this idea.

### Bandit and recovery

> **Explain like I'm 5.** Try buttons you have never tried, but return to buttons that helped before.

A bandit chooses among candidate actions called arms. Upper confidence bound scoring combines average reward with an exploration bonus for less-tested arms. Here rewards favor responsive and unfamiliar screens. A decay factor of 0.92 discounts earlier observations for each selected arm. After repeated changes below the static threshold of 0.15, the explorer tries recovery inputs. V2 changes which inputs it tries in that branch.

### Development, holdout and seeds

> **Explain like I'm 5.** Practice with one stack of games. Save another stack for a surprise test.

Development games can inform changes. Holdout games are reserved for milestone checks. A seed determines the game's starting randomness. Both agents get the same salt and game ID, combined into a reproducible integer. Scheduling and action arrival times can still vary. On the original two-minute calibration, the explorer's two development means differed by 0.0235 over 22 complete game pairs.

### Paired uncertainty and validity checks

> **Explain like I'm 5.** If one player wins one game by a lot but loses many others, check how sure you are before calling them better.

The gate averages the valid seed differences within each game, then calculates a mean and a 95% t interval across games. A lower bound above zero supports an improvement under that test. Also compare the size of the gain to measured seed noise. A speed below 0.95 times real time, refused actions, a failed episode or an absent reader can invalidate a measurement. Missing scores stay missing. A measured zero is a real score.

## Common mistakes and next steps

> **Explain like I'm 5.** Check the ruler and the clock before you blame the player.

Inspect `episodes.csv` for refused actions, speed and missing values. Use the per-game `steps.jsonl` to see what the agent actually pressed. Count a raw high score only on the calibrated scale for that game. Keep the original run and its seeds when repeating a comparison. A strong local change earns a longer paired test. The notebook must write its agent and start the inference server with internet off.

## Glossary

**Agent** — the program that chooses moves. **Episode** — one timed game. **Frame** — one screen image. **Reader** — evaluator code that measures a game. **Floor** — baseline used for zero. **Reference** — raw value mapped to one. **Proxy** — a local approximation of the competition evaluation. **Seed** — a repeatable source of randomness. **Gate** — a program that checks an explicit acceptance rule. **Public leaderboard** — Kaggle's score on the public game split.


## 7. Build v3 from the traces

> **Explain like I'm 5.** If someone pauses to read a board, give them time. If they have been sitting there a while, try a button from the instructions. When the instructions say to hold it down, give it a longer press.

A trace is a time-ordered record of the observation time, the action, and occasional evaluator readings. Read several seconds before the first increase in the score. On Lovely Drive seed A, v2 tapped S at 75.2 seconds, the explorer then kept selecting throttle inputs, and the first point appeared at 79.2 seconds. Seed B shows the same sequence at 53.6 and 57.2 seconds. The original explorer finished at zero twice. On Boing Kat, v2 instead tried 72 extra recovery Space taps per seed. Its best value fell from 178 to 38. These observations suggest an explanation; the score reader observes outcomes and cannot identify which individual press caused them.

V3 starts from the original explorer. It allows 27 consecutive quiet observations (about 5.4 seconds), keeps its ordinary opener actions, then probes every ninth quiet observation if more than one candidate key is available. It puts an explicitly named hold key first and presses it for 500 milliseconds. Other probes last 150 milliseconds. The quiet counter clears when the screen moves. See `v3_stall_recovery.py`.

To reproduce the two-minute screen, use a fresh output directory and the same original-explorer reference used for v2:

~~~powershell
& $py gga_eval/run_suite.py --agent v3_stall_recovery.py --games dev --minutes 2 --seeds a,b --out gga_eval/runs/repeat_v3
& $py gga_eval/gate.py run gga_eval/runs/repeat_v3
& $py gga_eval/gate.py compare gga_eval/runs/repeat_v3 gga_eval/runs/repeat_explorer --games dev
~~~

Complete flagged retries as in section 5. Compare scores on identical game/seed pairs and inspect the mean gain with the largest winner removed.

V3 scored **0.3457** against **0.2863** for the original explorer. There were 43 scored pairs across 22 games. Boing Kat and Gauntlet recovered their original scores on both seeds, and Lovely Drive reached the score ceiling twice. Four games improved, one declined and 17 tied. Removing Lovely Drive left an average gain of 0.0146. The overall paired 95% interval crossed zero, so the comparison did not qualify for ten-minute confirmation.

## 8. Test v4 on pointer-only games

> **Explain like I'm 5.** When the instructions say to click, try different spots. Watch whether a click opens something or earns a point.

V4 starts with the original explorer. During recovery it checks the controls for mouse-only wording. It downsamples the picture into a 16 by 10 layout and compares average brightness changes to recognize scenes. For each scene it first tries high-contrast regions that resemble buttons and then a grid, favoring less-visited regions. Its memory holds up to 32 layouts. Layout recognition is approximate and only runs during recovery.

Run the small test with the following command. Check validity with `gate.py run` on its output directory and compare the same six episodes to the saved original explorer results.

~~~powershell
& $py gga_eval/run_suite.py --agent v4_pointer_recovery.py --games petty_kingdoms,rogue_reversal,roads --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v4_screen
~~~

All six episodes passed. Both target games scored zero on both seeds, although the agent tried 52 distinct click coordinates in Petty Kingdoms and 49 in Rogue Reversal. The detector saw one recovery layout per episode. The three-game mean rose from 0.1650 to 0.1739 entirely through Roads, the control. V4 stopped at the screen. The full-suite v3 average covers a different set of games and cannot be compared directly with this three-game mean.

## 9. Find a menu control from pixels

> **Explain like I'm 5.** A button can look like a box, but sometimes its writing is easier to spot. Try clicking where the writing is and watch whether the game begins.

V5 groups similarly coloured pixels and looks for rectangles with a contrasting interior. It missed Start on both Petty Kingdoms seeds. V5b uses OpenCV Canny edge detection, which highlights sharp brightness changes. Morphological closing with a horizontal kernel joins nearby letter edges into word-sized shapes. Their centres become click candidates. It tries a fresh region after each stall, without knowing the game's name or the button coordinates. It requires OpenCV in addition to the base explorer dependencies.

V5 scored 0.2205 on the two-game screen. V5b reached 0.7475. Both located-button runs reached the first owned region at 8 seconds, then peaked at 10 and 6. Roads matched the original explorer. These two games were used to choose the method; the screen cannot measure performance on unseen games.

~~~powershell
& $py gga_eval/run_suite.py --agent v5_visual_buttons.py --games petty_kingdoms,roads --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v5
& $py gga_eval/run_suite.py --agent v5b_text_buttons.py --games petty_kingdoms,roads --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v5b
~~~

### Why fixing a game requires new baselines

> **Explain like I'm 5.** If the game's buttons were invisible yesterday, play it again with visible buttons before comparing players.

The corrected Rogue Reversal harness uses the stylesheet supplied with the game. Its Forward button now occupies 64 by 64 pixels and a click produced one point. On the repaired version idle scored zero and random scored four on both seeds, yielding a floor of zero and reference of eight. Explorer reached 28 and 29, but both final episodes missed the speed cutoff after three retries. The comparison gate uses the asset revision to keep old and corrected measurements distinct. Rebuild the scale with `python gga_eval/build_calibration.py` once the original calibration runs and the saved corrected baseline measurements are available.

### Test the button detector across development games

> **Explain like I'm 5.** If the player wins a game without using the new button trick, that win cannot tell us whether the trick helped.

Run the original explorer and v5b sequentially on the corrected suite. Apply the validity and retry steps from section 5 to each run before comparing.

~~~powershell
& $py gga_eval/run_suite.py --agent gga_eval/agents/ext_cpu_explorer.py --games dev --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v5b_base
& $py gga_eval/run_suite.py --agent v5b_text_buttons.py --games dev --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v5b_dev
& $py gga_eval/gate.py compare gga_eval/runs/repeat_v5b_dev gga_eval/runs/repeat_v5b_base --games dev
~~~

The original explorer averaged 0.2896 and v5b averaged 0.3681 on 41 common scored pairs across 21 games. Averaging each game's seeds first gives Blarglike the same weight even though it had only one valid pair. The gain was 0.0785, with a 95% interval from −0.0264 to +0.1835. Removing Petty Kingdoms reduced the gain to 0.0325. Of the four wins, only Petty Kingdoms and Radius Raid used the new text-target clicks. The interval crossed zero, so the project kept the original explorer as the reference and skipped the longer test.

## 10. Follow the controls in v6

> **Explain like I'm 5.** A button can work like a piano key or a doorbell. Sometimes you must keep pressing it. Sometimes you must let go before it works again.

Read the controls field before choosing a recovery action. V6 builds on v5b. It accepts intervening words in a click instruction like “Click the Let's start! button”. When a game asks for a specific held key, it tries a 500 millisecond hold after 27 quiet observations. For games with explicit key-release instructions, a movement sequence holds for 150 milliseconds and then clears the keys. The agent uses the brief and images. The score reader is reserved for evaluation.

Run each command separately. Check each suite and finish flagged retries using section 5 before comparing.

~~~powershell
& $py gga_eval/run_suite.py --agent gga_eval/agents/ext_cpu_explorer.py --games dev --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v6_base
& $py gga_eval/run_suite.py --agent v6_control_semantics.py --games dev --seeds a,b --minutes 2 --out gga_eval/runs/repeat_v6
& $py gga_eval/gate.py compare gga_eval/runs/repeat_v6 gga_eval/runs/repeat_v6_base --games dev
~~~

V6 averaged 0.3984 against the fresh explorer's 0.2837 across 22 games. V5b's earlier comparison covered 21 games, so a direct difference between the headline means mixes agent changes with a different game set. Lovely Drive went from zero on both v5b seeds to 19 and 21 raw. Lost Parents rose from zero to 1 and 4 without a calibrated scale. Ranger Down still scored zero. The overall gain of 0.1147 shrinks to 0.0262 without Lovely Drive and Petty Kingdoms. The 95% interval for the full comparison included zero, so the short test ended without a ten-minute confirmation.

> **Explain like I'm 5** We practiced on one set of games and then played a different set at the tournament. The scores come from different tests.

Kaggle scored v6 at 0.071 on the public games, up 0.009 from v1's 0.062. That single comparison cannot separate agent improvements from run-to-run variability. The local score of 0.3984 uses different games and reference values. Upload the complete notebook in `notebooks/` because the standalone Python file imports earlier versions that Kaggle does not have.

## V7 — Waiting to see what an action did

> **Explain like I'm 5** When you press a button, give the game a moment to react. If the same button keeps doing nothing in the same place, try another button for a little while.

V6 rewarded changes between successive pictures. V7 checks a gameplay action after two observations, about 400 milliseconds after choosing it at the normal pace. It subtracts an estimate of recent background motion so a blinking sign earns less credit. Visual change is still an imperfect measure of progress. For controls that work on key release, it also chooses again sooner.

> **Explain like I'm 5** Remember a room by its big shapes. Two rooms with the same wallpaper can still be different.

The screen signature is a 6 by 8 grid of average brightness values grouped into eight shades. After two nearly motionless responses to the same action in a matching view within 100 decisions, the agent temporarily avoids that choice for 30 decisions when alternatives exist. That pause is called a cooldown. A later visible response can clear the memory. A screen match can miss a real repeat if a moving object changes one tile.

To repeat the test, run the following from the competition folder. Use a fresh output folder for each version. Run each command separately and apply section 5's validity checks and retries before comparing. For the full suite change the games argument to dev for both agents and choose new output folders.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'ranger_down,bridge_the_gap,fat_kids_trampoline,lovely_drive,petty_kingdoms,roads,radius_raid'
& $py gga_eval/run_suite.py --agent v6_control_semantics.py --games $games --seeds a,b --minutes 2 --out gga_eval/runs/check_v6
& $py gga_eval/run_suite.py --agent v7_action_memory.py --games $games --seeds a,b --minutes 2 --out gga_eval/runs/check_v7
& $py gga_eval/gate.py compare gga_eval/runs/check_v7 gga_eval/runs/check_v6 --games dev
~~~

The seven-game average rose from 0.5047 to 0.6263. On 22 scored development games it rose from 0.3984 to 0.4541. The 95% interval for the gain spans −0.0163 to +0.1277, so the improvement over v6 remains uncertain. The cooldown count was zero. A useful follow-up is to test delayed feedback and faster key decisions separately. Keep the evaluation score reader outside the agent.

> **Explain like I'm 5** A player who starts faster may get overtaken in a longer race.

Repeat the seven-game commands with `--minutes 10` and new output folders. Compare raw values too. The two-minute reference caps each normalized score at 1, so Lovely Drive's 26 vs 42 on seed A counts as a tie. At ten minutes v7 averaged 0.7649 against v6's 0.8502. Fat Kids Trampoline fell from 4 and 5 to 1 and 2. The cooldown appeared on 14 decisions in Ranger Down seed B only. The seven-game difference has a wide 95% interval from −0.3168 to +0.1462. Keep v6 until another version demonstrates a reliable gain.

Kaggle scored v7 at 0.059, down 0.012 from v6. The seven-game long test and the public score both favored v6.

## V8a and v8b — Choosing controls and asking for visual advice

> **Explain like I'm 5** The pause button is useful, but pressing it while trying to move interrupts the game.

V8a starts from v6. It separates pause, reset and mute controls from ordinary moves, filters recovery actions, and removes keyboard actions for pointer-only games. A reset named in the brief can still be tried after sustained stillness. On seven games the mean rose from 0.5047 to 0.5872. Fat Kids Trampoline improved from 0 to 3 on seed A, while Roads fell on both seeds.

> **Explain like I'm 5** A helper looks at a picture while you keep playing. If the picture is too old, ignore the suggestion.

V8b sends screenshots and the control brief to Qwen3-VL 2B through Ollama on the same PC. A background thread waits for one answer at a time. The agent checks the game, elapsed time, screen changes and allowed inputs before applying a suggestion. Median reply time was 1.727 seconds. It used 83 of 157 replies. V8b averaged 0.6162, up 0.0290 over v8a. Both versions have wide uncertainty intervals. Petty Kingdoms fell from 2 twice with v8a to 1 twice with v8b. The larger test below shows why a small test can give a misleading lead.

From the competition folder run these one at a time. Finish validity checks and retries before starting the next run. Use the v6 seven-game scores as the comparison. Ollama must be running locally for v8b. Check the replies column or vision metadata to detect a silent fallback to v8a.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'ranger_down,bridge_the_gap,fat_kids_trampoline,lovely_drive,petty_kingdoms,roads,radius_raid'
& $py gga_eval/run_suite.py --agent v8a_control_filter.py --games $games --seeds a,b --minutes 2 --out gga_eval/runs/check_v8a
ollama show qwen3-vl:2b
& $py gga_eval/run_suite.py --agent v8b_vision_coach.py --games $games --seeds a,b --minutes 2 --out gga_eval/runs/check_v8b
ollama stop qwen3-vl:2b
~~~

### Checking all 41 development games

> **Explain like I'm 5** Compare runners on the same tracks. If a track is closed for one runner, leave it out for everyone.

Repeat the two commands with `--games dev` in new output folders. Use section 5 to retry failed runs, then compare each with the same v6 run. For example, from the competition folder after completing those runs, use the actual saved paths below.

~~~powershell
& $py gga_eval/gate.py compare gga_eval/runs/v8a_dev_2m gga_eval/runs/v6_dev_candidate_2m --games dev
& $py gga_eval/gate.py compare gga_eval/runs/v8b_dev_2m gga_eval/runs/v6_dev_candidate_2m --games dev
~~~

Each version had 40 matched scores on 20 games across both seeds. V6 averaged 0.4346 on that subset. V8a averaged 0.4309 and v8b averaged 0.4210. Both gained on seed A and lost more on seed B. Both confidence intervals included zero. Neither advanced to ten minutes. The earlier v6 average of 0.3984 used 22 games and would give the wrong ranking here.

> **Explain like I'm 5** One button can have two jobs. If you hide the restart button, you might also hide the start button.

Super Section uses Space for starting and restarting. The filter removed it everywhere. Neither candidate scored on either seed. A future test should separate menu actions from gameplay actions and count how often the advisor repeats a click without making progress.

## V9a — Reading controls in context

> **Explain like I'm 5** If a sign says “no mouse,” we should leave the mouse alone. If Space starts the game and also restarts it, we still need it to start.

V9a starts from v6. The parser checks which inputs the game explicitly rules out and keeps keys that have both a starting and a recovery role. It treats the 8 in an eight-second countdown differently from a command to press 8. Both versions of the code, the script and the bundled notebook, passed 1,680 synthetic action checks each. A legal action can still miss its timing.

> **Explain like I'm 5** Winning the practice round is encouraging. The bigger test tells us whether the idea works across more games.

Use the competition folder and finish one command before starting another. Follow section 5 for retries. To reproduce the comparison, use the same commands with v6_control_semantics.py and a separate output folder for v6.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'super_section,terraform,petty_kingdoms,roads,bridge_the_gap,fat_kids_trampoline,lovely_drive'
& $py gga_eval/run_suite.py --agent v9a_control_roles.py --games $games --seeds a,b --minutes 2 --frames-every 5 --out gga_eval/runs/check_v9a
& $py gga_eval/run_suite.py --agent v9a_control_roles.py --games dev --seeds a,b --minutes 2 --frames-every 5 --out gga_eval/runs/check_v9a --resume
& $py gga_eval/gate.py compare gga_eval/runs/check_v9a gga_eval/runs/check_v6_roles --games dev
~~~

Six games passed the initial comparison. V9a scored 0.6115 versus v6 at 0.5742. Super Section was too slow to include. On full DEV, v9a scored 0.4085 against 0.4132 for v6 across 20 matched games. The difference fell inside the uncertainty range. V8 and v9a each scored 20 games but their game lists differed, so their headline means cannot rank them directly. Retain v6. A useful next diagnostic is to check when each start input arrives relative to the title prompt.

## V9b — Checking menu labels before clicking

> **Explain like I'm 5** Ask a helper to read the sign. Check the word on the button before pressing it. Keep playing while the helper looks.

V9b adds a local background reader to v6. Qwen3-VL 2B reads the screen, and Python checks those words against menu controls in the brief. For a mouse action, a second pass locates the button and a third reads the small area around the point. Old replies and changed screens can be rejected. After an intervention the agent waits for a visible change before intervening again. The recorded difference after one second measures visual change, which can also come from animation.

> **Explain like I'm 5** Starting a board game sooner does not promise a better result if you choose different settings.

On Petty Kingdoms, v9b first recorded territory at 2.2 and 3.2 seconds. V6 took 7.2 seconds on both seeds. V9b peaked at one region twice, whereas v6 peaked at 10 and 6. The starting configuration could explain some of this difference. Inspect menu selections before comparing tactics.

From the competition folder, use the local Ollama installation with qwen3-vl:2b. Run each line separately. Use the saved v6 baseline or repeat the suite with v6_control_semantics.py in a separate folder. Check the vision field in steps.jsonl to make sure the model actually ran.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'super_section,terraform,petty_kingdoms,roads,bridge_the_gap,fat_kids_trampoline,lovely_drive'
ollama show qwen3-vl:2b
& $py gga_eval/run_suite.py --agent v9b_menu_advisor.py --games $games --seeds a,b --minutes 2 --frames-every 5 --out gga_eval/runs/check_v9b
& $py gga_eval/gate.py run gga_eval/runs/check_v9b
& $py gga_eval/gate.py compare gga_eval/runs/check_v9b gga_eval/runs/v6_dev_candidate_2m --games $games
ollama stop qwen3-vl:2b
~~~

All 14 episodes passed. The score fell from 0.5536 to 0.4840. This time Super Section passed speed checks, so compare with v6 on all seven games. V9a's earlier six-game average is not directly comparable. The interval for the change includes zero and the average failed to improve, so we kept v6.

## V10a — Can we tell what our actions changed?

> **Explain like I'm 5** Imagine the camera moves while you kick a ball. First see how the background moved. Then look for the extra movement of the ball.

**Optical flow** estimates where a patch moved between pictures. V10a follows up to 48 distinctive corners at 96 × 60 resolution. It follows each corner backwards too, dropping unreliable matches. With five or more persistent points it subtracts the median movement and uses the second largest remaining distance so one bad match cannot dominate. Fast scene changes clear the history. A 6-pixel marker on a 1600-pixel-wide screen shrinks to 0.36 pixels, so a stable background can hide a useful signal.

> **Explain like I'm 5** Wait for the button to work before deciding what it did. Something flashy can still be a mistake.

**Action feedback** compares motion before and after the game acknowledges a command. The change must exceed 0.35 pixels at least three times in the last five samples for that action. V10a adds at most 0.15 to a positive exploration reward. That reward guides future choices. The evaluation score stays separate. Motion can come from enemies, collisions or a restart, so this comparison cannot prove the player made progress.

> **Explain like I'm 5** Give both players the same games and starting conditions. Let them play longer to see if the early lead lasts.

V10a returns to v6 because v9b lost its menu test. The new screen includes Gravity Golf instead of Terraform. Gravity Golf has no reference, so keep its raw values separate. The six scored games rose from 0.5499 to 0.5707 with zero bonuses. Full DEV rose from 0.4017 to 0.4035 across 22 paired games. The 95% interval for the difference ran from −0.0325 to +0.0362, allowing both a loss and a gain. At ten minutes the six games fell from 0.9086 to 0.7844. Fat Kids Trampoline dropped from 1.0 to 0.5 on both seeds. Keep v6. Next test whether a larger view of a small target helps predict when to release.

![Matched score changes for each game](images/v10a.png)

Run from the competition folder after setup. Each command finishes before the next starts. Use the existing matched v6 baseline or run the same suite with v6_control_semantics.py first. For speed failures repeat the affected suite with --resume --redo "@$out/redo.txt" and recheck the gate.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'bridge_the_gap,gravity_golf,roads,lovely_drive,fat_kids_trampoline,super_section,petty_kingdoms'
$out = 'gga_eval/runs/check_v10a_2m'
& $py gga_eval/run_suite.py --agent v10a_visual_tracking.py --games $games --seeds a,b --minutes 2 --frames-every 5 --out $out --resume
& $py gga_eval/gate.py run $out
& $py gga_eval/run_suite.py --agent v10a_visual_tracking.py --games dev --seeds a,b --minutes 2 --frames-every 5 --out $out --resume
& $py gga_eval/gate.py run $out
& $py gga_eval/gate.py compare $out gga_eval/runs/v6_dev_candidate_2m --games dev
foreach ($agent in 'v6_control_semantics','v10a_visual_tracking') {
    $out = "gga_eval/runs/check_${agent}_10m"
    & $py gga_eval/run_suite.py --agent "$agent.py" --games $games --seeds a,b --minutes 10 --frames-every 5 --out $out --resume
    & $py gga_eval/gate.py run $out
}
& $py gga_eval/gate.py compare gga_eval/runs/check_v10a_visual_tracking_10m gga_eval/runs/check_v6_control_semantics_10m --games $games
~~~

## V10b — How long should we hold the button?

> **Explain like I'm 5** A stick grows while you hold the button. Find the middle of the next platform, measure how fast the stick grows and let go when it will reach the middle.

**Native resolution** keeps a six-pixel marker visible in the original screen. V10a shrank it below one pixel. V10b starts from v6, reads the control instructions and searches for connected groups of similarly colored pixels. It checks two rows below a marker for solid platforms. It finds the starting edge on either side of the gap. Two matching observations help avoid acting during scrolling.

> **Explain like I'm 5** If the stick grows 20 dots each tick and the target is 160 dots away, hold for eight ticks.

**Adaptive timing** divides distance by estimated speed and rounds to a whole simulation frame. An eight-frame hold at 20 frames per second lasts 0.4 seconds. A single sequence schedules both press and release. While the sequence runs, skip avoids interrupting it. A live observation measured 79 pixels after four frames. Updating the prior of 20 with 65% weight on 79 ÷ 4 gives about 19.84 pixels per frame for the next attempt. Growth measurements start from acknowledged input time. The aiming routine instead requires a stationary ball and varies hold time by distance and retry count. It never fired in the Gravity Golf trials, so that part is unverified.

> **Explain like I'm 5** Filling one cup until it overflows cannot make up for another cup being empty.

**Score clipping** caps each local game at 1. On Bridge the Gap a raw 4 already fills the cup. V10b scored 146 and 60 over ten minutes, up from 3 and 3. That adds only 0.25 per seed after clipping. Fat Kids Trampoline lost 0.75 per seed using the original fallback. The six-game mean fell from 0.9086 to 0.8253, 0.0409 above v10a's 0.7844. The earlier seven-game screen improved from 0.5499 to 0.6749 and full DEV improved from 0.4017 to 0.4217. The full DEV interval for the change was −0.0551 to +0.0951. We need evidence on another mechanic before promoting the agent.

![V10b matched changes on six scored games](images/v10b.png)

From the competition folder, use the setup and retry procedure in the v10a section. Keep the same game builds and seeds. The last loop is needed only if the two-minute comparison looks promising and matched long runs are unavailable.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$games = 'bridge_the_gap,gravity_golf,roads,lovely_drive,fat_kids_trampoline,super_section,petty_kingdoms'
$out = 'gga_eval/runs/check_v10b_2m'
& $py gga_eval/run_suite.py --agent v10b_timed_pointer.py --games $games --seeds a,b --minutes 2 --frames-every 5 --out $out --resume
& $py gga_eval/gate.py run $out
& $py gga_eval/run_suite.py --agent v10b_timed_pointer.py --games dev --seeds a,b --minutes 2 --frames-every 5 --out $out --resume
& $py gga_eval/gate.py run $out
& $py gga_eval/gate.py compare $out gga_eval/runs/v6_dev_candidate_2m --games dev
foreach ($agent in 'v6_control_semantics','v10b_timed_pointer') {
    $out = "gga_eval/runs/check_${agent}_10m"
    & $py gga_eval/run_suite.py --agent "$agent.py" --games $games --seeds a,b --minutes 10 --frames-every 5 --out $out --resume
    & $py gga_eval/gate.py run $out
}
& $py gga_eval/gate.py compare gga_eval/runs/check_v10b_timed_pointer_10m gga_eval/runs/check_v6_control_semantics_10m --games $games
~~~

> **Explain like I'm 5** Let the old player try again to see whether the game itself is hard to repeat.

**Baseline repeatability** matters here. Fresh runs of unchanged v6 also scored 1 and 1 on Fat Kids Trampoline, matching v10b. Keeping the first results prevents us from choosing the comparison that favors our new agent. Repeat the same tests for both agents before claiming a general win.

## V11 — Shaping the road around obstacles

> **Explain like I'm 5** Hold a ribbon under a toy car. Lift the ribbon over a wall or lower it under a roof. Keep it still when the car already fits.

**Routing** chooses the road controller only when the instructions describe dragging to shape a road, track or terrain. Other controls use v10b. The Roads routine looks for a large yellow button in the lower part of the screen to start again after a crash.

> **Explain like I'm 5** Look across the road and mark the rows with red bricks. Pick a blank space tall enough for the whole car.

**Obstacle detection** uses a quarter-size image to save time. Red pixels mark hazards. Dilation expands them slightly to close gaps between bricks. The controller scans from 19% of the screen width to the right edge. It leaves extra space over the wheels for the car body. If the current height is unsafe it prefers a wide nearby gap. A held mouse command moves the road and a skip preserves the command. Different colors or a different camera could break this assumption.

> **Explain like I'm 5** Give two drivers the same easy restart button and let only one steer. Compare how far each travels.

**Ablation** removes one feature to measure its contribution. In two minutes v6 averaged 907 m. V11 with steering disabled averaged 2,061.5 m. With steering it averaged 4,050 m. At ten minutes v6 averaged 1,285.5 m and v11 averaged 4,545 m. The ten-minute local score rose by 0.2983 to 1.0000. One game cannot establish improvement across the entire suite.

![Roads distances with and without steering](images/v11.png)

From the competition folder after setup, run the following one episode at a time. The small temporary file disables steering in its own worker. Each suite finishes before the next begins.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
New-Item -ItemType Directory -Force gga_eval/runs | Out-Null
@'
import v11_road_control as controller
controller.corridor = lambda red, current: current
Agent = controller.Agent
'@ | Set-Content gga_eval/runs/v11_fixed.py
foreach ($minutes in 2,10) {
    $agents = @('v6_control_semantics.py','v11_road_control.py')
    if ($minutes -eq 2) { $agents += 'gga_eval/runs/v11_fixed.py' }
    foreach ($agent in $agents) {
        $tag = [IO.Path]::GetFileNameWithoutExtension($agent)
        $out = "gga_eval/runs/check_roads_${tag}_${minutes}m"
        & $py gga_eval/run_suite.py --agent $agent --games roads --seeds a,b --minutes $minutes --frames-every 1 --out $out --resume
        & $py gga_eval/gate.py run $out
    }
}
~~~

Check raw_best and speed in each episodes.csv. Recheck any run below 0.95 speed. The saved baseline used five-second screenshots. Use the same capture interval for a new paired comparison. The next useful transfer test is a game with different obstacle colors and a similar control mechanic.

## V12 and v12b — Two players on one trampoline

> **Explain like I'm 5** Give each player one side to guard. Start turning before reaching the edge because you keep moving for a little while.

**Position feedback** uses each new image to decide whether to change direction. V12 inherits v11 and activates when the game describes a trampoline with WASD and arrow controls for two players. It finds the long dark mat and looks for the two small player labels. Nearby dark pixels are grouped into connected components. One player travels on each half. Divide distance from the outer edge by mat width. At less than 0.065 turn inward. At more than 0.42 turn outward. Between those limits keep the current direction. This use of two thresholds, called hysteresis, prevents small measurement errors from flipping direction each frame. Release after five frames if the next update is late.

> **Explain like I'm 5** One fall costs five good hits. Try different ways to stay on the mat and count the points.

**Controlled comparisons** keep the seed and duration fixed. On seed A, 90 seconds of horizontal patrol scored two. Adding continuous upward or downward input scored zero each. Two-minute tests on seeds A and B improved from 0 and 1 for v6 to 3 and 1 for v12. Ten-minute peaks rose from 4 and 5 to 12 and 7. Both versions hit the local normalized limit of 1.0 on the original comparison. The later v6 repeat only reached 1 and 1, so keep both baselines visible.

> **Explain like I'm 5** The players can still be in the picture when the game is over. If the whole picture stops moving, try starting again.

**Stall recovery** is the v12b change. During patrol it checks whether the image bytes stay identical for at least 1.5 seconds. It taps Escape and resets direction. The new rounds earned one and two points before timeout. Peak scores stayed at 12 and 7. A static menu in a different game may be normal, so this check applies only during patrol. A moving end screen could evade detection.

![Raw trampoline peaks across the same two seeds](images/v12.png)

Run from the competition directory after setup. Each loop runs one episode at a time. Use a fresh output folder for an independent repeat. Inspect the action log for restart_frozen and verify the value changes afterwards.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($agent in 'v6_control_semantics','v12_trampoline','v12b_restart') {
    foreach ($minutes in 2,10) {
        $out = "gga_eval/runs/check_${agent}_trampoline_${minutes}m"
        & $py gga_eval/run_suite.py --agent "$agent.py" --games fat_kids_trampoline --seeds a,b --minutes $minutes --frames-every 1 --out $out --resume
        & $py gga_eval/gate.py run $out
    }
}
~~~

Take care when player labels overlap or cross halves. A useful next test is to predict stopping distance from the last two positions. Check that it reduces five-point falls without losing the ability to score.

## V13 — Gravity Golf

> **Explain like I'm 5** A little ball sitting on a big circle can look like a bump. Draw the big circle first. The bump tells you where the ball is.

**Circle fitting** estimates a planet's centre and radius from bright pixels on the black playfield. V13 repeatedly fits the circle and discards pixels too far from the rim. It uses the remaining protrusion to locate an attached ball. It waits for a stationary ball before pressing the mouse. Short shots along the surface line up a transfer. The red arc identifies the goal. Dotted marks near a boundary warn of a risky flight while the mouse is held. At two minutes v13 improved from v6's 1 / 0 to 4 / 3 holes. At ten minutes it improved from 1 / 0 to 7 / 5.

> **Explain like I'm 5** Four photos during one turn show whether the ball kept moving forward or turned back.

**Frame sampling** and decisions run at different rates. The harness supplies images every 0.05 seconds at 20 fps and accepts decisions every four frames. Save each available timestamped JPEG after dispatch. Check for missing frames before measuring speed. V13b used the red arc to recover a small goal and increased power on repeat transfers. On seed A the second attempt at hole eight came within 5.6 pixels of the rim. It bounced away, then later attempts succeeded. Ten-minute counts rose to 10 / 7.

![Measured ball distance on the second transfer of hole eight](images/v13.png)

> **Explain like I'm 5** If the ball keeps returning to your feet, try pushing it sideways or at a different angle.

**Changing the shot** starts with a direction toward the centre and a sideways direction along the rim. V13c restricted pointer movement to the play area. V13d added small recovery shots when the image froze. Both tied v13b at 10 / 7. V13e changes the two components after eight rim attempts. It reached 16 / 7 and the separate repeat reached 16 / 7. Seed B still stalled after seven completions. These raw hole counts do not measure strokes saved. No calibrated normalized score is available.

To reproduce from the competition folder, run the following after setup. For a repeat, choose a new output folder. A shorter capture interval increases disk use.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$out = 'gga_eval/runs/check_v13e_10m'
& $py gga_eval/run_suite.py --agent v13e_rim_search.py --games gravity_golf --seeds a,b --minutes 10 --frames-every 0.05 --out $out
& $py gga_eval/gate.py run $out
~~~

Check raw_best in episodes.csv and inspect numbered JPEGs around each release in steps.jsonl. A valid run can have an empty normalized score. Never replace a missing reference with a hand-picked denominator.

## V13f — Did the ball actually stop?

> **Explain like I'm 5** A bouncing ball can pass the same spot twice. Look at the pictures in between before deciding that it stopped.

The v13e agent saw near-matching positions 200 ms apart. In seed B's last attempt the 50 ms pictures showed motion. After release the ball disappeared while the marker stayed in place. V13f compares a small square around the ball across all available frames in that decision. If at least three pixels differ by more than 30 grayscale levels in an intermediate frame, it waits. This avoids reacting to a change elsewhere on the screen.

> **Explain like I'm 5** Push sideways to move around a small circle. A push straight into the circle can leave you in the same place.

For a goal planet under 18 pixels in estimated radius, v13f adjusts the sideways and inward parts after two attempts. Both changes together took B from seven to eight completed holes. A stayed at sixteen. Both results repeated. We cannot attribute the extra hole to either individual change alone. The graph uses estimated ball centres. The next image after the last plotted point showed a new level.

![Seed B hole eight final shot](images/v13f.png)

Run these commands from the competition folder after setup. Fresh folders preserve the earlier results.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($trial in 1,2) {
    $out = "gga_eval/runs/check_v13f_$trial"
    & $py gga_eval/run_suite.py --agent v13f_contact.py --games gravity_golf --seeds b,a --minutes 10 --frames-every 0.05 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check raw_best, speed and errors. The level reader samples roughly once per second, so the recorded completion time may lag the image showing the new layout.

## V14 and V14b — Off Line

> **Explain like I'm 5** — Follow the green stripe. Step aside before an orange block hits you. If you need health, grab a little blue square on the way back.

The big square starts near the bottom of a 640 × 640 screen. Staying on that row gives more time to see incoming blocks. Score grows while the square touches the stripe. The black area at the top of the square shows how much health is missing.

### Terms and techniques

> **Explain like I'm 5** — Imagine walking home on stepping stones. Look ahead for a safe way home before choosing the next stone.

**Dynamic programming** compares left, right and stationary moves at each possible position. V14 works backwards from 33 frames ahead. It adds a cost for being off the stripe and a much larger cost for hitting orange. A health pickup reduces the cost once at its expected crossing. The agent sends four moves and plans again. This keeps it from chasing every blue square.

> **Explain like I'm 5** — The game takes a moment to hear you. Think about where you will be when it hears the next instruction.

**Input delay** measured four frames. Each frame lasts 50 ms and one step moves about 12 pixels. The previous command can still move the square by 48 pixels before a new command starts. V14 adds that pending motion to the position it sees.

> **Explain like I'm 5** — If a falling ball gets faster, you need to move sooner.

**Speed estimation** matches similar orange rectangles at the same horizontal position. Divide their vertical change by four frames. V14 rejected a jump from 48 to 60 pixels per observation because it allowed only nine pixels of change. V14b accepts movements from 40 to 160 pixels and takes the median, the middle measurement. It also changes the collision margin with speed. We tested those changes together.

![Off Line first paired runs](images/v14.png)

At two minutes v6 scored 36 / 28, v14 reached 432 / 432 and v14b reached 642 / 642. At ten minutes the proxy rose from 0.1204 to 0.5531 to 1.0000. Divide raw points by 781 and cap at one. Keep raw scores to compare runs above the cap. V14b scored 1,252 / 1,251 and repeated at 1252 / 1251. The two seeds produced very similar paths, so these trials give limited evidence about unfamiliar games.

### Reproduce the comparison

> **Explain like I'm 5** — Give each player the same time and the same chances.

From the competition directory, run each test in sequence. Use a fresh output directory when repeating a test.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($agent in 'v6_control_semantics.py','v14_line.py','v14b_speed.py') {
    foreach ($minutes in 2,10) {
        $out = "gga_eval/runs/check_$($agent)_$minutes"
        & $py gga_eval/run_suite.py --agent $agent --games off_line --seeds a,b --minutes $minutes --frames-every 0.2 --out $out
        & $py gga_eval/gate.py run $out
    }
}
~~~

Check both seeds for zero action errors and speed at least 0.95. Keep the Jam copy separate because it uses a different screen layout. For further work, check how well the estimator handles blocks moving faster than 40 pixels per frame.

## V15 — Falling Down

> **Explain like I'm 5** — Imagine bouncing on the ceiling. You jump down, float back up and catch the next ledge from underneath. The faster you go down while the screen moves, the more points you earn.

The local game lacks its player picture. The agent can still see platforms and the black game-over screen. A pointer movement nudges the hero about five pixels. Repeating a mouse position can leave the hero still. The agent changes the pointer height each frame while steering horizontally.

### Terms and techniques

> **Explain like I'm 5** — When you cannot see the jumper, watch the ledges move.

**Screen feedback** means using visible changes to judge whether an action worked. Group touching red or green pixels into rectangles, discard small patches and match the rectangles by horizontal position. Their typical vertical shift estimates scrolling. Start by aiming for the platform near row 288. After the first scroll, aim for the lowest visible platform above row 470. The game starts moving in the background before the first jump, so click to launch.

> **Explain like I'm 5** — When a gap is wide, leave from the near edge and keep going until you cross.

**Target locking** keeps a destination for several decisions. If both following platforms are over 190 pixels away on the same side, aim 40 pixels toward that edge. When scrolling settles near the bounce, keep the new destination for 28 frames, or 1.4 seconds. Alternate this method with centre steering after a loss. Waiting avoids leaving early, and keeping the target avoids turning back while the screen scrolls.

> **Explain like I'm 5** — Two players can both fill the score bar even if one went much farther.

**Score clipping** limits the local score to one above 16 points. V6 reached 7 / 8 at two minutes, averaging 0.4688. V15 omitted the launch click and scored 0 / 0. V15b added the click and reached 99 / 22, averaging 1.0. V15c turned early and fell to 93 / 8, averaging 0.75. V15d delayed the turn and alternated attempts, recovering 99 / 22. V15e increased the offset and locked the target, reaching 99 / 71. Use raw depth to distinguish the last two versions.

![Falling Down scores on two seeds](images/v15.png)

At ten minutes v6 reached 8 / 8, v15b 99 / 22 and v15e 99 / 71. The code taken from the notebook scored 99 / 71 in the repeat. The first two-minute B test of v15e lost one score reading during a restart at 49.1 seconds. Its peak had already appeared at 14.2 seconds. Two seeds on one game give limited evidence about other layouts.

### Reproduce the tests

> **Explain like I'm 5** — Give each player a separate turn so nobody slows down the other player.

Run from the competition directory after setup. Use a fresh output folder for each repeat.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($agent in 'v6_control_semantics','v15_bounce','v15b_launch','v15c_edge','v15d_delay','v15e_cross') {
    foreach ($minutes in 2,10) {
        if ($minutes -eq 10 -and $agent -notin 'v6_control_semantics','v15b_launch','v15e_cross') { continue }
        $out = "gga_eval/runs/check_$($agent)_$minutes"
        & $py gga_eval/run_suite.py --agent "$agent.py" --games falling_down --seeds a,b --minutes $minutes --frames-every 0.2 --out $out
        & $py gga_eval/gate.py run $out
    }
}
~~~

Check for zero action errors and speed of at least 0.95. A black game-over screen needs a restart click. After the reload the new round needs a launch click. To study the remaining missed jumps, compare pointer travel with platform spacing before the last bounce.

## V16 — Jam Off Line

> **Explain like I'm 5** — The same board sits in a larger window. Find the board first so the old ruler still works.

**Cropping** selects part of a screenshot without changing the size of the objects. V16 checks the control brief, screen dimensions, white margin and background colour. It takes a 640 × 640 square from the centre of a 1600 × 1000 screenshot. The 512 × 512 play area keeps a margin of 64 pixels on every side. Each arrow step is still 12 pixels. The v14b planner can therefore keep its measured speed and delay. Using the whole screenshot would place the player on the wrong row.

> **Explain like I'm 5** — Count with the same ruler each time.

**Raw ticks** are the local Jam reader's units. Compare them only within this game. The host version uses a different display scale. V15e delegated this layout to the fallback. The matched live control was v6. V6 reached 315 / 399 at two minutes and 518 / 891 at ten. V16 reached 6,325 / 6,384 and then 14,521 / 12,277. The ten-minute local mean rose from 0.8246 to 1.0 because the reference is 798. Only one ten-minute pair was run. This experiment shows transfer between two versions of a game. New mechanics still require testing.

![Jam Off Line scores](images/v16.png)

From the competition directory, use a fresh output folder per trial.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($agent in 'v6_control_semantics','v16_centered') {
    foreach ($minutes in 2,10) {
        $out = "gga_eval/runs/check_$($agent)_jam_$minutes"
        & $py gga_eval/run_suite.py --agent "$agent.py" --games jam_off_line --seeds a,b --minutes $minutes --frames-every 1 --out $out
        & $py gga_eval/gate.py run $out
    }
}
~~~

Check speed and action errors. A useful follow-up is to disable healing pickups alone and measure the change in raw ticks.

## V17 — Asteroid Capitalist

> **Explain like I'm 5** — Fly where the sky is quiet. Point ahead of moving spaceships and keep firing. A big reward comes late.

The score is the best amount earned in one attempt. V16 reached 640 on both seeds in ten minutes. The new route uses the brief about flying, aiming, firing and kills. It looks for the Play screen, then holds the fire button while sending movement keys. All experiments used the same official sample.

| Version | Two minutes A / B | Ten minutes A / B | Ten-minute mean proxy |
|---|---|---|---|
| v16 | — | 640 / 640 | 0.1111 |
| v17 | 2410 / 2400 | 3270 / 3390 | 0.5781 |
| v17b | 2190 / 2240 | 3390 / 7750 | 0.7943 |
| v17c | 2250 / 2270 | 3190 / 4170 | 0.6389 |
| v17d | 2610 / 2570 | 4660 / 4200 | 0.7691 |
| v17e | 2610 / 2570 | 4730 / 4780 | 0.8255 |
| v17f | 2690 / 2570 | 8290 / 8370 | 1.0000 |

### Terms and techniques

> **Explain like I'm 5** — Two red wings belong to one ship. Join them before counting the ships.

**Morphological closing** fills narrow gaps in a colour mask. V17 uses a tall 13 × 2 filter at half resolution to group the wings. It doubles the coordinates for the full image. **Leading a target** uses the change between observations to aim where the ship may be after the input delay and projectile travel. This raised the mean from 0.1111 to 0.5781.

> **Explain like I'm 5** — A safe road now can have a truck crossing it by the time you arrive.

**Collision prediction** compares moving up, moving down and braking. V17b added risk from ships crossing the left edge to the existing blue shot prediction. Its short score fell on both seeds but the long mean reached 0.7943. V17c simulated 27 possible three-move sequences after the queued command. Its estimate of drift was imperfect and the mean fell to 0.6389. We returned to v17b as the base.

> **Explain like I'm 5** — A bonus across a busy road may cost more than it gives you.

**Pickup selection** looks for compact stationary icons across two observations. V17d added pickups and large-ship aiming. Its mean improved over v17c but stayed below v17b. V17e avoided a dangerous distant pickup and aimed at the centre of both large wings. The vertical motion repeats in roughly 210 frames. The agent estimates the future position from the current height and speed using a sine wave. Both changes were tested together. V17f reduced crossings between flanks and earned the final payout on both seeds.

> **Explain like I'm 5** — Stopping after two minutes would be like leaving a race before the finish line.

**Clipping** limits each score to one at 5,760 dollars. The last 3,250 dollars arrived after six minutes on each seed. The agent extracted from the notebook repeated 8,290 / 8,370. The repeated lines overlap in the plot. Two development seeds cannot tell us how well the route handles a new layout.

![Best value over ten minutes](images/v17.png)

From the competition directory, run a fresh pair after setup. Change the agent name to reproduce earlier rows.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v17f_$minutes"
    & $py gga_eval/run_suite.py --agent v17f_flank.py --games asteroid_capitalist --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Look for zero action errors and speed of at least 0.95. Avoid restarting simply because points stop increasing during the large ship fight. For further study, isolate pickup selection from the aiming change and check activation on other briefs.

## V18 — Stay Off the Line

### Reading the board and planning a route

> **Explain like I'm 5** — Earn more by going right. Watch the moving tips and give them space to turn.

V18 samples the centres of the 49 visible columns and eight rows. A green cell marks the player. Orange and brown cells are blocked. A **risk map** spreads extra cost from brown heads toward cells they might enter over six updates. The weights are estimates. **Dynamic programming** compares the value of waiting or moving one square in each direction, working backwards over ten taps. Reward rises until column 24. The best two taps run before the next decision. Unlike Off Line, touching a line loses the attempt.

> **Explain like I'm 5** — Take a photo before pressing the button so you know which move the photo shows.

**Input timing** matters when observations and actions share a frame boundary. V18b sends a one-frame release before each keydown and a final release. V18 predicted 2,104 of 2,928 and 1,859 of 2,876 consecutive active positions correctly. V18b matched every such position on the first ten-minute pair. The worst seed improved by 6,656 points while the raw mean fell. Both versions already scored one on the capped scale. Measure cuts separately before assuming they improve survival.

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v17f_stay_10m | 10.0 | 1456 / 2563 | 1.0000 |
| v18_trails_2m | 2.0 | 5142 / 8921 | 1.0000 |
| v18_trails_10m | 10.0 | 37986 / 12246 | 1.0000 |
| v18b_phase_2m | 2.0 | 7815 / 8905 | 1.0000 |
| v18b_phase_10m | 10.0 | 20955 / 18902 | 1.0000 |
| v18b_repeat_10m | 10.0 | 20955 / 18902 | 1.0000 |

![Stay Off the Line first paired runs](images/v18.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v18_$minutes"
    & $py gga_eval/run_suite.py --agent v18b_phase.py --games stay_off_the_line --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

## V19 — Lovely Drive

### Terms and techniques

> **Explain like I'm 5** — Imagine backing up while looking through the front window. The road far away shows where you have been.

V19 held reverse without steering and improved on v18b. V19b added **line fitting**. Sample yellow pixels on horizontal strips near the bottom, find each strip's centre, then fit a straight line through those centres. The slope estimates sideways displacement and the intercept at the horizon indicates heading. Combine them to choose left, right or straight. This improved both seeds over throttle alone.

> **Explain like I'm 5** — Press the pedal to get moving. Then give it short pushes to keep the speed steady.

**Duty cycle** is the share of time a key is held. After acceleration, use two throttle frames out of four. V19c accelerated longer and improved the short peaks, but A crashed. V19d used 320 frames and corrected earlier. B reached 1,916 while A peaked at 504.

> **Explain like I'm 5** — Wait for the last turn to take effect before asking for another big turn.

**Delay compensation** estimates the effect of the last steering command. V19e improved A to 645. V19f used a wider neutral zone, adjusted the correction strength and sent the two equivalent steering keys together. Both seeds reached 1,916 twice. Never judge this game by the local normalized score alone. Its reference of 2 hides almost every difference here. To isolate the benefit of paired controls, keep the gains fixed in a future test.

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

![Lovely Drive first paired runs](images/v19.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v19_$minutes"
    & $py gga_eval/run_suite.py --agent v19f_pair.py --games lovely_drive --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

## V20 — Ranger Down

### Terms and techniques

> **Explain like I'm 5** — Count the things in the backpack each time you look. Remember the biggest pile.

The local proxy adds keys, chips and disks and records the highest total. Six items give 0.5 and twelve or more give 1.0. Keep the raw counts to distinguish larger inventories. V19f reached 6 on both seeds in ten minutes.

> **Explain like I'm 5** — A tree looks darker at night, so compare it with the sky in the same picture.

V20 samples pixel centres and sets a brightness threshold halfway between lightest and darkest samples. Count dark pixels across each tile and in its upper half to distinguish ruins and other targets. This depends on the original display scale. V20 reached 12 / 6 in two minutes.

> **Explain like I'm 5** — After taking a step, check whether the trees moved past you.

V20b compares how many tiles match the previous view unchanged and shifted by one square. Only move the map marker if the shifted view wins. That lifted B to 10 at two minutes and gave 27 / 16 at ten. V20c discards a map when the island appears to restart or exploration stalls. This helped resume searching but scored 26 / 16. Counting actions alone can hide a lack of progress.

> **Explain like I'm 5** — Walk to a place where you can see lots of new ground.

Breadth-first search checks reachable tiles in order of walking distance. Keep the first direction on each route. V20d favours rangers and ruins, then scores unexplored edges by distance and the number of unknown squares in a seven by seven window. It also permits twelve attempts per ruin. Two minutes gave 11 / 15 and ten gave 26 / 31. Next, vary the search limit alone to isolate its effect.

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

![Ranger Down first paired runs](images/v20.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v20_$minutes"
    & $py gga_eval/run_suite.py --agent v20d_frontier.py --games ranger_down --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

### V20e — Checking movement after a prompt

> **Explain like I'm 5** — Slide the old map one square. If the trees and rocks line up again, keep the map.

A prompt can cover a normal move. V20e compares the inner seven by seven tiles with the previous picture shifted by the requested direction. Ignore fog on either side. Keep the map if at least 16 tiles are comparable, at least 80% agree and the shifted view beats the stationary view. The overlap minimum prevents a few common tiles from deciding the match.

> **Explain like I'm 5** — The first player to find a treasure can still finish with fewer treasures.

The recorded peak on C after two minutes improved from 7 to 8. At ten minutes C fell from 27 to 24 while A and B stayed at 26 and 31. Both versions averaged 1.0 on the capped proxy. Keep v20d. A shorter test would have picked the slower route to 12 on C. With only one new seed, avoid tuning the thresholds to this island.

![Ten-minute peaks and time to reference](images/v20e.png)

To repeat the comparison from the competition folder, run each agent sequentially. Use a fresh folder for each repeat.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($agent in 'v20d_frontier','v20e_scroll') {
    $out = "gga_eval/runs/check_$agent"
    & $py gga_eval/run_suite.py --agent "$agent.py" --games ranger_down --seeds c,a,b --minutes 10 --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

## V21 — Tir

### Terms and techniques

> **Explain like I'm 5** — Each time the spaceship takes a picture, it stops. Start the motor again.

The previous agent scored 1 / 1 after ten minutes. V21 sends Down then Up every 40 frames, or two seconds at 20 frames per second. That gave 5 / 4 after two minutes. V21b increased those short results to 6 / 5 with side trips.

> **Explain like I'm 5** — If the game keeps giving you a trophy for the same win, count it once.

The original long test awarded a bonus every two seconds after the end. We excluded the pair. V21c masks the probe and the border and counts bright pixels. Fewer than twelve means wait and look again. The clean ten-minute scores were 311 / 16.

> **Explain like I'm 5** — Walk sideways to a new planet, scan it, then walk back to your trail.

V21d groups neighbouring bright pixels into connected components. Estimate each object's centre, fly sideways about ten pixels per frame and scan once. Reverse and compensate for motion during the turn. This lifted the scores to 319 / 20. Only A included a 300-point win. The capped score cannot show this difference. For another test, compare the time to each discovery on additional DEV seeds.

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v20d_tir_10m | 10.0 | 1 / 1 | 0.5000 |
| v21_strip_2m | 2.0 | 5 / 4 | 1.0000 |
| v21b_detour_2m | 2.0 | 6 / 5 | 1.0000 |
| v21c_stars_10m | 10.0 | 311 / 16 | 1.0000 |
| v21d_survey_10m | 10.0 | 319 / 20 | 1.0000 |
| v21d_repeat_10m | 10.0 | 319 / 20 | 1.0000 |

![Tir first paired runs](images/v21.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v21_$minutes"
    & $py gga_eval/run_suite.py --agent v21d_survey.py --games tir --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

## V22 — Shapeblocks

### Terms and techniques

> **Explain like I'm 5** — Pick up a puzzle piece, carry it across the table and let go over its shadow.

The fallback made no correct drops. V22 compared outlines and scored 630 / 630. V22b sampled a common grid and improved to 3,330 / 3,051 at two minutes. V22c combined moving with letting go and scored zero. V22d restored a full frame of held movement and kept tighter colour checks, reaching 5,904 / 6,129. Always wait for the whole mouse sequence to finish.

> **Explain like I'm 5** — Put two paper shapes on top of each other and see how much lines up.

A silhouette is a binary mask of the pixels belonging to an object. Dice similarity is twice the shared area divided by the sum of the two areas. A perfect match gives one. Sample the same 36 by 36 positions in each cell so equally shaped pieces line up. Matching the best available pair first is fast but can leave a confusing pair. Mark failed pairs and try the alternatives.

> **Explain like I'm 5** — If the same mark appears on every floor tile, it probably belongs to the floor.

V22e removed repeating wallpaper everywhere. This reduced the short scores to 3,636 / 3,492. A crowded board can hide the wallpaper. Use that check only when few pieces remain. At ten minutes v22d scored 6,309 / 8,919 and v22f improved to 11,331 / 10,089. V22g counted edges even with very little flat colour inside, reaching 20,250 / 23,481. V22h adjusted the switch point to grid size and reached 24,336 / 24,759. There is no normalized score for this game. Reject speed below 0.95 even when the score looks good.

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

![Shapeblocks first paired runs](images/v22.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v22_$minutes"
    & $py gga_eval/run_suite.py --agent v22h_adaptive.py --games shapeblocks --seeds a,b --minutes $minutes --frames-every 1 --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

## V23 — Hyperspace

### Terms and techniques

> **Explain like I'm 5** — Imagine two clocks. Your ball can jump between them, but the hands keep moving while you decide.

A tap changes rings at the same angle. Find the larger green circle near a rim and measure its angle from the centre. Estimate where red enemies and blue pickups will meet it. A screenshot arrives every four input frames. At 20 frames per second with 60 simulation ticks per second, that is twelve ticks between decisions. V23 checks ticks 11 through 42. If the motion of a red object is unclear, try both directions. This reached 24 / 20 in two minutes and 46 / 40 in ten, up from the previous ten-minute 14 / 10.

> **Explain like I'm 5** — Look for trouble on both tracks before you jump. A plan is too late if you miss the moment to move.

V23b used dynamic programming. It kept the lowest predicted cost of reaching each ring at each future frame. Collisions cost more than switches and blue pickups reduce cost. Acting only on the first planned frame missed threats between decisions. Scores dropped to 8 / 17 at two minutes. V23c checked the next five frames, lifting A to 32 while B fell to 13. Its ten-minute 35 / 18 trailed v23 on both. Keep v23.

> **Explain like I'm 5** — Check the number while the ball is still moving. A number can change after a crash.

The counter continued through the ending animation. Active screenshots show at least 43 / 39 on the first long v23 pair. The table tracks the evaluator peaks. Compare them within this game only. A useful future test would measure survival time across attempts alongside the highest score.

| Run | Minutes | Raw A / B | Mean proxy |
|---|---|---|---|
| v22h_hyper_10m | 10.0 | 14 / 10 | — |
| v23_orbits_2m | 2.0 | 24 / 20 | — |
| v23_orbits_10m | 10.0 | 46 / 40 | — |
| v23b_plan_2m | 2.0 | 8 / 17 | — |
| v23c_window_2m | 2.0 | 32 / 13 | — |
| v23c_window_10m | 10.0 | 35 / 18 | — |
| v23_repeat_10m | 10.0 | 46 / 40 | — |

![Hyperspace first paired runs](images/v23.png)

> **Explain like I'm 5** — Give both players the same time on the same playground. Save each try separately.

Run from the competition folder after setup. Use fresh output names for repeats. Earlier versions can be selected by changing the agent filename.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $interval = if ($minutes -eq 2) { 0.2 } else { 0.5 }
    $out = "gga_eval/runs/check_v23_$minutes"
    & $py gga_eval/run_suite.py --agent v23_orbits.py --games hyperspace --seeds a,b --minutes $minutes --frames-every $interval --out $out
    & $py gga_eval/gate.py run $out
}
~~~

Check both speeds against 0.95 and confirm zero action errors. Keep the holdout untouched during development. Two seeds give evidence for this game only.

## V24 — Domination

> **Explain like I'm 5** — Pour paint into a corner. It spreads through same-colour squares that share an edge.

The baseline stayed at zero behind the instructions. A flood fill finds all connected squares of one colour by visiting neighbours above, below, left and right. Try a new colour and compare the size of the new region with the old one. Choosing the biggest immediate gain is a greedy rule. It gave player one 48% and 58% on A and B when both sides used it.

> **Explain like I'm 5** — You move both teams, but only the first team’s territory counts here.

V24b takes the smallest legal gain for player two. The actual shares of 99.5% and 99.25% both round upward to 100%. The test measures cooperation. Use the balanced comparison to judge a game where both sides try to expand. A useful next experiment is to look ahead one opposing move.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v24_control_10m | 10 | 0 | 0 |
| v24_balanced_2m | 2 | 48 | 58 |
| v24_balanced_10m | 10 | 48 | 58 |
| v24b_share_2m | 2 | 100 | 100 |
| v24b_share_10m | 10 | 100 | 100 |
| v24_team_repeat_10m | 10 | 100 | 100 |

![Domination raw scores](images/v24.png)

## V25 — The Rainbow Is Right There

> **Explain like I'm 5** — Count every coin you picked up, even if you spent it later.

V25 bought the first affordable upgrade and earned 38 / 39 in two minutes. V25b saved for income purchases and reached 42 / 41. The balance can fall while cumulative gold increases.

> **Explain like I'm 5** — Make the coins bigger or make them come faster. Choose the faster path to buying both.

The plan estimates gold per second as (0.4 + 0.16 × Mane level) × (1 + Sparkle level). At each pair of levels, compare waiting for either purchase plus the remaining wait at its new levels. This technique is dynamic programming. The plan assumes steady arrivals, so the agent still checks the button before buying.

> **Explain like I'm 5** — A filled flag can be orange or blue as well as pink.

V25c searched a taller strip for pink markers and earned 1,193 / 1,186 in ten minutes. V25d combined this version with Domination for saved-screen checks only. V25e looks at the brightest minus the darkest colour channel. It matched v25b at two minutes, yet reached 5,339 / 5,284 in ten. A short test can hide the effect of compounding income.

> **Explain like I'm 5** — Each helper checks whether it knows the game before passing it along.

V25f checks the unicorn brief first, then the territory controls, then the older policies. Each handler delegates unfamiliar briefs and resets its state between games. Test both games again after combining them. Next, compare the order against buying Mane first across more development seeds.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v25_control_10m | 10 | 156 | 157 |
| v25_shop_2m | 2 | 38 | 39 |
| v25b_income_2m | 2 | 42 | 41 |
| v25c_pennants_10m | 10 | 1193 | 1186 |
| v25e_colour_2m | 2 | 42 | 41 |
| v25e_colour_10m | 10 | 5339 | 5284 |
| v25f_team_10m | 10 | 5339 | 5284 |

![The Rainbow Is Right There raw scores](images/v25.png)

### Repeat the combined tests

> **Explain like I'm 5** — Give each player the same time and check that the game ran fast enough.

From the competition folder after setup, run the following block in one shell per game. Set the other shell's game to rainbow_right_there. Use fresh output folders for repeats. Change the agent filename to reproduce a previous iteration. Both games use raw measurements because the local suite lacks a calibrated reference for them.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$game = 'domination'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v25f_${game}_${minutes}"
    & $py gga_eval/run_suite.py --agent v25f_team.py --games $game --seeds a,b --minutes $minutes --frames-every 2 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and speeds of at least 0.95. Keep holdout games untouched.

## V26 — Nine Lives

> **Explain like I'm 5** — Look for the cat’s eyes and the cheese. Check where the dogs are going before you run.

Colour masks keep pixels in a chosen range. Matching two green eyes helps distinguish the cat from isolated green objects. Compare the dogs’ current positions with the last screen to estimate their speed.

> **Explain like I'm 5** — Try two moves in your head and take the safest first step.

With nine steering choices twice, there are 81 possible paths. Score each by distance to cheese and predicted distance from dogs. Only commit to the first direction before checking again. The two-minute peaks were 22 / 19. Over ten minutes they reached 50 / 70 from the old 0 / 1. Fast-moving packs still cause restarts. Test whether more safety margin helps in crowds.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v26_control_10m | 10 | 0 | 1 |
| v26_chase_2m | 2 | 22 | 19 |
| v26_chase_10m | 10 | 50 | 70 |
| v26_team_repeat_10m | 10 | 50 | 70 |

![Nine Lives raw scores](images/v26.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v26_$minutes"
    & $py gga_eval/run_suite.py --agent v27b_team.py --games nine_lives --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V27 — Super Bunny

> **Explain like I'm 5** — Wait for the moving step to come to you before you jump.

The green shelf moves two arena pixels per frame. Its vertical position gives the phase, meaning where the platform is in its repeating motion. The policy uses measured practice-stage spacing and speeds.

> **Explain like I'm 5** — Check that the next jump will still work after you finish eating.

A recursive search tries a landing, then looks for a valid continuation. It backs up when a later jump fails. Reserve ten frames in the air and forty for eating. Both seeds scored 13,500 in two and ten minutes, up from zero. The v27b notebook combines both routes. A different starting stage would require new measurements.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v27_control_10m | 10 | 0 | 0 |
| v27_shelves_2m | 2 | 13500 | 13500 |
| v27_shelves_10m | 10 | 13500 | 13500 |
| v27b_team_10m | 10 | 13500 | 13500 |

![Super Bunny raw scores](images/v27.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v27_$minutes"
    & $py gga_eval/run_suite.py --agent v27b_team.py --games super_bunny --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V28 — Lost Parents

> **Explain like I'm 5** — If a child says their dad has a red shirt and blue shorts, find all the blue shorts first. Then look above each pair for red.

V28 opens the flat view. Each line of the bubble occupies 18 pixels vertically. A gap of more than four columns between ink positions separates words. Because the vocabulary and font are fixed, the width of each word in its sentence position identifies the desired features. A different font could break this shortcut. A color mask marks pixels in a chosen color range. Outlines around these pixels give possible shorts. Looking above and sideways handles standing and reclining people. The distance transform measures how far each pixel is from the edge, so the agent can click inside the patch. This reached **17 / 24** in two minutes.

> **Explain like I'm 5** — Swimming trunks can look different through blue water. Look at where the person is standing before deciding what color you see.

V28b moves the water boundary right to keep beachgoers near the shore in the search. For a shirtless target it accepts water-tinted colors in the sea. It gives a lower rank to a candidate wearing the wrong shirt. This combination gained **16 on A and 6 on B** at two minutes. An automatic skip after three mistakes gets more expensive each time, so a few wrong choices can use much of a round.

> **Explain like I'm 5** — When the timer runs out and another round begins, keep the biggest number from a single round.

The ten-minute comparison uses the highest number of parents found in one round. V27b reached **0 / 9** and the v28b notebook export reached **47 / 45**. Use the raw readings because the normalized score is unavailable. These two seeds test the current layout and do not measure performance on unseen games.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v28_control_10m | 10 | 0 | 9 |
| v28_beach_2m | 2 | 17 | 24 |
| v28b_water_2m | 2 | 33 | 30 |
| v28b_water_10m | 10 | 47 | 45 |

![Lost Parents raw scores](images/v28.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v28_$minutes"
    & $py gga_eval/run_suite.py --agent v28b_water.py --games lost_parents --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V29 — Protect the Base

> **Explain like I'm 5** — You get a coin if you stop a monster before it gets to the wall. If it is already there, push it back first.

The previous agent earned 0 / 0 over ten minutes. A **last hit** is the hit that finishes an enemy. V29 moves diagonally to the first attacker and uses Backspace to push it away from the wall. Space deals damage when released. Two quick press-and-release pairs fit each 0.2-second decision. Holding the key misses those extra hits.

> **Explain like I'm 5** — Watch the little green line above the monster. Aim for where it will be when your hand gets there.

A **color mask** marks dark green pixels. The agent keeps thin horizontal groups of those pixels in the lane to locate the health bar. Each arrow tap moves the hero four pixels. Counting those taps estimates the hero position. Four frames of delay at 20 frames per second let the attacker move another eight pixels. V29 accounts for this delay, steps into range, then follows the attacker during five of its twelve taps. After each win it moves up the lane. A missed tap can put the estimate out of sync.

> **Explain like I'm 5** — Stand near the entrance where you can reach every new monster without chasing it.

At (312, 76) the hero is close enough to attack and avoids making a new enemy dodge. Repeating a one-frame press and one-frame release earned **54 / 54** at two minutes. The ten-minute export earned **294 / 294**, a gain of 294 gold on each seed over v28b. Compare at equal durations. The two seeds produced identical totals on this layout. There is no human reference here for converting gold into a normalized score.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v29_control_10m | 10 | 0 | 0 |
| v29_intercept_2m | 2 | 54 | 54 |
| v29_intercept_10m | 10 | 294 | 294 |

![Protect the Base raw scores](images/v29.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v29_$minutes"
    & $py gga_eval/run_suite.py --agent v29_intercept.py --games protect_the_base --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V30 — Space Invaders Reimagined

> **Explain like I'm 5** — A clock rings every two minutes. You earn a point for being there when it rings. Shooting more enemies cannot make it ring sooner.

The first wave starts when play begins. Each later wave needs slightly more than 120 seconds. The highest reachable wave in ten minutes is five. V29 and v30 both reached **5 / 5**. A short test would miss the second wave, so compare the ten-minute traces directly.

> **Explain like I'm 5** — Look for the Start button, then swim down the slope where shots disappear.

The detector finds a light rectangle about 100 pixels wide and 20 pixels tall inside the menu. It retries while the button remains visible. After the menu closes, holding Left for 80 frames at 20 frames per second gives four seconds of movement. Releasing the key lets the player settle. The remaining skip replies leave the controls alone. Wave 5 first appeared at 481.2 seconds on both seeds, compared with 493.2 and 488.2 seconds for v29. This saves actions and start time, with no score gain. All four episodes eventually showed Game Over.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v30_control_10m | 10 | 5 | 5 |
| v30_shelter_10m | 10 | 5 | 5 |

![Space Invaders Reimagined raw scores](images/v30.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 10) {
    $out = "gga_eval/runs/check_v30_$minutes"
    & $py gga_eval/run_suite.py --agent v30_shelter.py --games space_invaders_reimagined --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V31 — Theos Escape

> **Explain like I'm 5** — Watch the door and make sure the counter changes when the player goes through it.

The old reader looked at a canvas. It missed progress because the game controller lives inside a function. The local evaluator now reads the saved room number separately from the agent. Room numbers begin at zero. On that same measurement v30 reached 1 / 1 in ten minutes.

> **Explain like I'm 5** — Imagine a runner who turns around when they jump off a wall. Clap exactly when they touch it.

A jump is a one-frame Space press followed by a release. Offline route search tries jumping and waiting at possible contacts, keeping paths that reach the key and exit. Each list records the jump times in frames since the start tap. The gray hint panel marks the next start. V31 reached 3 / 3 at two minutes. V31b uses shorter routes, reaching index 3 at 99.2 seconds versus 102.2 for v31 and index 10 at 556.2 seconds. That is nine rooms beyond the v30 ten-minute control on each seed. Timing is specific to this practice layout. The agent has no further route from index 10.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v31_control_fixed_10m | 10 | 1 | 1 |
| v31_dungeon_2m | 2 | 3 | 3 |
| v31b_vault_10m | 10 | 10 | 10 |

![Theos Escape raw scores](images/v31.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v31_$minutes"
    & $py gga_eval/run_suite.py --agent v31b_vault.py --games theos_escape --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V32 — Rogue Reversal

> **Explain like I'm 5** — The counter is a pedometer. Each trip down the hallway and back adds steps.

V32 checks for two stacked arrowheads in each direction by comparing dark pixels at the tips and sides. Two backward taps leave the first dialogue area. Then the hero walks three rows down and three up. Each mouse press lasts one frame and the release lasts one frame. In a 20-frame second that permits ten steps. Repeating timed sequences reached **1,196 / 1,196** in two minutes and **5,996 / 5,996** in ten. The ten-minute control reached **143 / 143**. This measures walking, with no quest completion.

> **Explain like I'm 5** — If the ruler ends at eight, two longer walks can both reach the end of the ruler.

The proxy divides steps by eight and caps the result at one. Both agents scored 1.0. Keep the raw counts alongside it. Software compositing means Chromium uses the CPU to assemble this game's pictures. Use the included local launcher for these comparisons and check the speed gate before accepting results. The agent itself needs no special launcher for inference.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v32_control_css_10m | 10 | 143 | 143 |
| v32_patrol_css_2m | 2 | 1196 | 1196 |
| v32_patrol_css_10m | 10 | 5996 | 5996 |

![Rogue Reversal raw scores](images/v32.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v32_$minutes"
    & $py gga_eval/run_css.py --agent v32_patrol.py --games rogue_reversal --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V33 — Backout

> **Explain like I'm 5** — Imagine the ball is hot. Move the paddle out of its way before it arrives.

V33 measures the distance the ball traveled between two pictures and divides by four frames to estimate its speed. It estimates where the ball will touch an edge, accounting for reflections. Light and dark green distinguish opposite paddle directions. Because a key moves two paddles together, the agent checks which edge the ball is approaching. The agent keeps tapping Space to boost and retry. When the ball vanishes it waits for a new pair of positions before steering again.

> **Explain like I'm 5** — Keep the best round even after a new round begins.

The old scoring helper was looking at the sound system. The corrected local reader keeps the larger of the displayed score and the previous high score. Both versions used that reader. V33 went from 4,158 / 1,784 at two minutes to 4,158 / 6,142 at ten. Against the ten-minute v32 control the gains were 3,931 and 5,838. Seed B needed more time to reach its high score. These are two examples and cannot predict every run.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v33_control_10m | 10 | 227 | 304 |
| v33_paddles_2m | 2 | 4158 | 1784 |
| v33_paddles_10m | 10 | 4158 | 6142 |

![Backout raw scores](images/v33.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v33_$minutes"
    & $py gga_eval/run_css.py --agent v33_paddles.py --games backout --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V34 — Cavebots

> **Explain like I'm 5** — Dig out helpers, give them power, and put the important machine behind the guards.

V34 finds green blocks by counting matching pixels inside grid squares. It uncovered bots but energy ran low. V34b built a generator before spending more energy. Both versions showed resource bars from 0.8 to 119.6 seconds in each short run. A turret needs five energy and ten iron. V34c added iron mining and later turret attempts, then moved the Core behind the defensive line. Do not pan the camera during these opening orders.

> **Explain like I'm 5** — Seeing a player still on the field tells us they are playing. Only the game clock can tell us their exact time.

The resource bar contains three blue labels. The audit scans every saved picture and separates runs of visible labels. V33 displayed a defeat time of 334 seconds on both seeds. Its visible bar lasted slightly longer. V34c kept the bar from 0.8 to 599.6 seconds on each seed and the Core was visible in the last picture. This is visual evidence only. The held-back reader is unavailable and normalized scores remain empty.

| Run | Minutes | HUD seconds A | HUD seconds B |
|---|---:|---:|---:|
| v34_control_10m | 10 | 337.0 | 337.2 |
| v34_mine_2m | 2 | 118.8 | 118.8 |
| v34b_power_2m | 2 | 118.8 | 118.8 |
| v34c_defend_10m | 10 | 598.8 | 598.8 |

![Cavebots visible HUD duration](images/v34.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v34_$minutes"
    & $py gga_eval/run_suite.py --agent v34c_defend.py --games cavebots --seeds a,b --minutes $minutes --frames-every 0.5 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

The standard gate excludes these runs because the host reader is missing. Use gga_eval/cavebots_spans.py on the recorded folders listed in the table, or update its folder list for new tests. The control used a 0.2-second capture request. Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V35 — Dodge That Shit

> **Explain like I'm 5** — Look at two pictures to see which objects are falling fastest. Choose a gap you can reach before they land.

V35 used template matching, which finds copies of a small shape in a larger picture. This separates overlapping objects. It confused gray background pixels with the player. Seed B failed the playback check. V35b required more red than blue in the player region and reached **13.9 / 61.8** in two minutes.

> **Explain like I'm 5** — Imagine drawing all the safe paths on graph paper and tracing back from the safest finishing point.

Dynamic programming assigns a cost to every position and future frame. Danger near a falling object costs more than moving. One frame allows 4.5 pixels of movement, represented by nine half-pixel cells. The first four frames are already committed. V35c looked ahead 38 frames and varied the preferred edge after a reset. The new peaks were **63.9 / 61.8** in two minutes, a gain of 50 seconds on A.

> **Explain like I'm 5** — If a restarted game ignores a held key, let go and try again.

V35c’s ten-minute B trace showed a stuck player and slow playback. V35d releases the arrow when the player stays still at spawn despite repeated movement commands. Both ten-minute tests passed with **64.0 / 99.3** seconds. Use the best single life. The prior long control also failed playback, so a matched long gain is unknown.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v35b_edge_2m | 2 | 13.9 | 61.8 |
| v35c_retry_2m | 2 | 63.9 | 61.8 |
| v35d_release_10m | 10 | 64 | 99.3 |

![Dodge That Shit raw scores](images/v35.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v35_$minutes"
    & $py gga_eval/run_css.py --agent v35d_release.py --games dodge_that_shit --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V36 — Captain Katamov

> **Explain like I'm 5** — Imagine a bug on a train track. Remove the tracks on both sides of the bug before it can reach any houses. Leave yourself a way out.

Read the brief, then detect the heading and the short centered completion prompt on a quarter-size grayscale image. Only this route expects the 1600 × 1000 view. Sequence durations are in 20 Hz frames. The camera follows the ship. Hold Space to drop charges at tile centers. Double back on the central path, turn right and escape. On level two, teleport as controls unlock and reverse below the server. On horizontal lanes, mine both exits but leave the server available until a virus appears. Later stages delay that maneuver by one second per stage. The spawn server varies, so a sound route can still lose.

> **Explain like I'm 5** — A sign can disappear before you read it. Try the next move if the game stays quiet for too long.

In the v36f A trace a transient alert replaced the level-complete prompt after the 114 s attempt. The HUD showed two offline and 1,100 points but no new sequence followed. v36g tries the next route after 12 s without a prompt and lets a loss panel settle for 2.5 s. Recovery is a guess. A visible loss resets the route. The policy uses screen prompts and elapsed time, with no score reader or game internals at runtime.

> **Explain like I'm 5** — A slow clock can give a player extra thinking time. Check the clock on both games before counting their points.

The v35d control had no accepted pair. A reached 1,100 and all three B attempts fell below 0.95×. No calibrated reference or matched gain is claimed. v36 was an offline draft. In slow two-minute diagnostics, v36b reached 3,100 / 3,100 and v36c–e reached 6,000 / 6,000. The five-frame first press in v36e still planted on the server. A two-frame pulse in v36f left it intact and produced 8,900 / 6,000. At ten minutes v36f reached 8,900 on each seed, but B ran at 0.947×. These incomplete or slow pairs are excluded.

v36g had a valid short pair, but the ten-minute A runs were too slow (0.941×, 0.943×, 0.947×). The first route often ended in a collision on the right server. v36h adds a six-frame left turn at frame 50 to double back at the bend. Its short pair scored 6,000 each but B ran at 0.949× on all three attempts. At ten minutes the 41 / 36 stage-one starts led to 41 / 36 stage-two sequences. A first recorded 8,900 at 436.2 s and B at 516.2 s. Both kept issuing sequences through 595.8 s. The next opportunity is the fifth stage, where the first virus has more possible spawn points.

The chart shows only passing pairs, with a different version in each panel. The command below uses the Windows laptop's CPU selection, above-normal process priority, 1 ms timer request and Chromium rendering options. It needs psutil and logical processors 0, 2, 4, 6, 8 and 10. Adapt the CPU list for another machine. The 10-minute command extracts the notebook agent into the ignored runs folder.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v36g_recover_2m | 2 | 8900 | 6000 |
| v36h_bend_10m | 10 | 8900 | 8900 |

![Captain Katamov raw scores](images/v36.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$agent = 'v36g_recover.py'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v36_$minutes"
    if ($minutes -eq 10) {
        $agent = "$out-export.py"
        & $py -c "import sys,json,pathlib; nb=json.loads(pathlib.Path('notebooks/v36h_bend.ipynb').read_text(encoding='utf8'));pathlib.Path(sys.argv[1]).write_text(''.join(nb['cells'][2]['source'][1:]),encoding='utf8')" $agent
        if ($LASTEXITCODE -ne 0) { break }
    }
    & $py -u -c "import sys,ctypes,psutil;p=psutil.Process();p.cpu_affinity([0,2,4,6,8,10]);p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS);sys.path.insert(0,'gga_eval');import run_suite;from gga import browser;ctypes.windll.winmm.timeBeginPeriod(1);browser.CHROMIUM_ARGS.extend('--enable-gpu-rasterization --enable-zero-copy --disable-accelerated-2d-canvas --disable-gpu-vsync --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows'.split());run_suite.main()" --agent $agent --games captain_katamov --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V36i–k — Captain Katamov

> **Explain like I'm 5** — If the bug can start in two places, close both ends of the hallway they share.

v36i keeps the first bend and the middle routes from v36h. On the second map, turn back over the bridge to the lower pair, teleport facing north and mine the three upper junctions. This avoids relying on the virus spawning at one particular server. On the last map, disable a central server, teleport east and place charges on either side of the long upper lane. Two possible spawn sites are trapped in the same section. The last cut lands just after the virus appears. A different spawn can still cost an attempt.

> **Explain like I'm 5** — A scoreboard can show a big number for a moment and then reset. Read the winner sign and check the whole score before putting the controls down.

v36i could restart after a win. v36j checks the victory banner, field widths and zero digits before holding the end screen. v36k also checks the shape of the thousands digit so a lower score ending in three zeros cannot pass that test. The detector uses the 1600 × 1000 screen and the English prompt layout. A hidden alert can cause a speculative advance, as on A at 108 s. The confirmation check rejected that attempt and play resumed. The policy reads no private game state.

> **Explain like I'm 5** — A race that ends after two minutes cannot tell us who crosses the finish line in minute six.

Use v36k for Captain Katamov. Both ten-minute notebook runs cleared all five levels and ended at the maximum 13,000 points, up 4,100 per seed from v36h. Seed A first showed 13,000 at 196.2 s and B at 341.2 s. The victory detector confirmed the end screen at 200.4 s and 345.0 s. Playback was 0.982× / 0.971× with zero action errors. The two-minute peaks were 6,000 each, so short episodes missed both wins.

A perfect level awards 100 points per disconnected user, 200 more per offline user at completion and a 500-point clean bonus. The five maps have 2, 5, 8, 8 and 12 users. With no infections, cumulative scores are 1,100 → 3,100 → 6,000 → 8,900 → 13,000. The last screen showed 12 offline and zero infected on both seeds.

Replay uses the Windows laptop with psutil, six selected logical processors, above-normal priority, a 1 ms timer request and Chromium rendering flags. Adapt the CPU list on other machines. Start from the competition folder. The ten-minute command exports the agent from the notebook. Preserve the logs and screenshots locally. After a successful pair, run the included checker with Python assertions enabled. It substitutes individual digits in memory to make sure the agent rejects 10,000, 11,000 and 12,000.

The old v35d control, v36i ten-minute pair and v36j two-minute pair each missed the 0.95× playback requirement on at least one seed through three attempts. They are excluded. v36j and v36k tied at 13,000 on both accepted long runs. The reason for choosing v36k is its stricter finish check.

| Run | Minutes | A | B |
|---|---:|---:|---:|
| v36h_bend_10m | 10 | 8900 | 8900 |
| v36i_corridor_2m | 2 | 6000 | 6000 |
| v36j_finish_10m | 10 | 13000 | 13000 |
| v36k_perfect_2m | 2 | 6000 | 6000 |
| v36k_perfect_10m | 10 | 13000 | 13000 |

![Captain Katamov raw scores](images/v36i.png)

> **Explain like I'm 5** — Give each player the same amount of time on the same playground.

Run from the competition folder after setup. Select fresh output folders for repeats. Change the agent filename to try earlier versions.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$agent = 'v36k_perfect.py'
foreach ($minutes in 2,10) {
    $out = "gga_eval/runs/check_v36i_$minutes"
    if ($minutes -eq 10) {
        $agent = "$out-export.py"
        & $py -c "import sys,json,pathlib; nb=json.loads(pathlib.Path('notebooks/v36k_perfect.ipynb').read_text(encoding='utf8'));pathlib.Path(sys.argv[1]).write_text(''.join(nb['cells'][2]['source'][1:]),encoding='utf8')" $agent
        if ($LASTEXITCODE -ne 0) { break }
    }
    & $py -u -c "import sys,ctypes,psutil;p=psutil.Process();p.cpu_affinity([0,2,4,6,8,10]);p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS);sys.path.insert(0,'gga_eval');import run_suite;from gga import browser;ctypes.windll.winmm.timeBeginPeriod(1);browser.CHROMIUM_ARGS.extend('--enable-gpu-rasterization --enable-zero-copy --disable-accelerated-2d-canvas --disable-gpu-vsync --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows'.split());run_suite.main()" --agent $agent --games captain_katamov --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

Verify the saved ten-minute run with `& $py gga_eval/check_katamov.py gga_eval/runs/check_v36i_10`. Check for zero action errors and playback speed of at least 0.95. Use the holdout only for final evaluation.

## V37 — Backspace Figadore

> **Explain like I'm 5** — Aim where the ship will be when the missile gets there. If you turn your head, the whole scene moves too.

The agent measures red shapes in a half-size picture. It uses the camera angle to estimate range, then subtracts the effect of its own turn before estimating sideways speed. The lead covers four frames of input delay plus the estimated missile flight time. Turn by about six degrees per frame, up to four frames per decision, and keep Space held. Sweep right when the target disappears.

> **Explain like I'm 5** — The scoreboard can look like a target and a shiny spaceship can look like a trophy. Check where the colors appear and what happened just before.

Despite the platformer brief, the player pilots a ship. A hit turns a red invader grey and earns one point. Nearby ships can become infected again, so 39 initial red ships across five waves do not imply a score ceiling. Both long traces reached wave five and kept scoring, with no confirmed victory. The game uses a fixed internal randomizer, so matching A and B scores provide limited evidence about different trajectories.

The original v37 detector mistook gold score digits for distant enemies. v37b masked that area and tightened the red filter. v37c stopped on the rotating title model. Its 1.0× playback and zero score illustrate why we check the actual actions. v37d requires a live infection gauge before accepting the two-line gold end screen. The victory branch still needs a live win to test. On the final export, each seed logged one launch, 2,691 aiming decisions and 301 scans. No second launch occurred.

The route uses the description and controls and preserves the v36k fallback. It assumes 1600 × 1000 and estimates range using the settled camera pitch. This is less precise during level transitions. Retest the exact notebook on faster rendering hardware before promotion. No normalized reference is available.

> **Explain like I'm 5** — A slow game gives more time to react. Check both clocks before trusting the score.

Keep v36k as the release. Candidate v37d scored 72 / 72 at two minutes and 450 / 450 at ten minutes. All three ten-minute attempts on each seed produced the same peak and final score with zero action errors. Speeds were 0.899 / 0.900, 0.880 / 0.887 and 0.887 / 0.899. All missed the 0.95 cutoff. The control also failed, so there is no accepted gain. The table shows the last attempt per folder.

| Trial | Minutes | Points A / B | Speed A / B | Decision |
|---|---:|---:|---:|---|
| v36k_perfect | 2 | 12 / 12 | 0.799 / 0.81 | Below speed cutoff |
| v37_intercept | 2 | 35 / 35 | 0.901 / 0.901 | Below speed cutoff |
| v37b_hull | 2 | 72 / 72 | 0.881 / 0.856 | Below speed cutoff |
| v37c_saved | 2 | 0 / 0 | 1.0 / 1.0 | Rejected false win |
| v37d_rescue | 2 | 72 / 72 | 0.89 / 0.891 | Below speed cutoff |
| v37d_rescue | 10 | 450 / 450 | 0.887 / 0.899 | Below speed cutoff |

![Diagnostic scores and playback](images/v37.png)

From the competition folder after setup, try the module first. For ten minutes extract the notebook cell exactly. The commands below use the repository software launcher. The recorded Windows trials also selected logical CPUs 0, 2, 4, 6, 8 and 10, above-normal priority and four raster threads with partial raster disabled. Rendering speed varies by machine. Run each check in a fresh folder. A failed speed check excludes that episode.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
& $py gga_eval/run_css.py --agent v37d_rescue.py --games backspace_figadore --seeds a,b --minutes 2 --frames-every 2 --out gga_eval/runs/check_v37_short
& $py gga_eval/gate.py run gga_eval/runs/check_v37_short
& $py -c "import pathlib,json; p=pathlib.Path; nb=json.loads(p('notebooks/v37d_rescue.ipynb').read_text(encoding='utf8'));p('gga_eval/runs/check_v37.py').write_text(''.join(nb['cells'][2]['source'][1:]),encoding='utf8')"
& $py gga_eval/run_css.py --agent gga_eval/runs/check_v37.py --games backspace_figadore --seeds a,b --minutes 10 --frames-every 2 --out gga_eval/runs/check_v37_long
& $py gga_eval/gate.py run gga_eval/runs/check_v37_long
~~~

### Backspace Figadore follow-up

> **Explain like I'm 5** Imagine steering a toy plane with a remote. By the time it turns, the plane you wanted to catch has moved.

In v37e the ship accelerates toward distant targets once aligned, accounts for extra travel and scans in three-frame turns. In v37f it ranks ships by their predicted bearing after the pending turn, rejects more uncertain motion estimates and limits turns to three frames while continuing the previous search direction. Each test changed several things together, so the scores cannot isolate any single change.

Bearing means the direction of the other ship relative to the nose of our ship. At 20 frames per second, three frames of steering last 0.15 seconds. The shorter turn can prevent overshooting but can also leave a target out of sight for longer.

> **Explain like I'm 5** A slow camera can make a quick player look slow.

Playback speed compares simulated time with the time spent running the game. A valid score here requires at least 0.95×. A separate 15-second v37d diagnostic captured six Chromium FpsRateLimited events on compositor updates and 42 rate-limited refresh attempts. The first gap between capture requests was about 309 ms, compared with 50 ms per simulated frame. The other five gaps followed the same pattern. Switching Chromium modes did not eliminate the stalls. The trace identifies a capture delay but does not establish its underlying cause. The evaluator and cutoff are unchanged.

Both two-minute trials used the notebook exports, seed A then B. Each pair ran twice. The table records the retries. The first speeds were 0.889 / 0.889 for v37e and 0.895 / 0.897 for v37f. Each retry reproduced the first scores with zero action errors. Neither cleared 0.95× or matched v37d's provisional 72 / 72. Both remain diagnostic and were dropped before ten minutes.

| Trial | Points A / B | Retry speed A / B |
|---|---:|---:|
| v37e_pursuit | 64 / 64 | 0.888 / 0.886 |
| v37f_track | 51 / 51 | 0.897 / 0.895 |

To repeat the test, use the notebook extraction command above with v37e_pursuit and then v37f_track in place of v37d_rescue. Give each export and output directory a fresh name. Use the two-minute setting and --frames-every 1 with each export. Check each run with gate.py before comparing scores.

## V38 — Far From Ground Control

> **Explain like I'm 5** The longer the spaceship keeps flying, the more stars it gets. When it crashes, a new flight starts from zero.

A life earns about 12 points per simulated second. That puts a two-minute flight near 1,440 points if it starts immediately. Menu time reduces that ceiling. A hit costs 20 health and the ship regains about 0.9 health per second up to 100. Meteors can arrive from any direction and become more numerous every 500 points. The ship keeps sliding for a while after you let go of an arrow.

> **Explain like I'm 5** Watch a rock twice to see where it is going. Before you steer, imagine where both you and the rock will be when the ship stops sliding.

The agent uses the description and controls to select this game. It looks for the words “planetary probe” and “joystick”. Other games go to v36k. The menu and replay buttons have different red borders. The agent clears its movement history on each fresh start.

The detector shrinks the screenshot by half, then crops the 300-pixel-wide middle strip. HSV separates hue (color), saturation (how vivid it is), and value (brightness). Connected components group touching pixels. The largest vivid red patch locates the ship. Dark or olive patches below the health bar mark possible meteors.

> **Explain like I'm 5** A step near the far end of a playground looks smaller than the same step near you.

Perspective changes the number of pixels between objects. The agent converts each patch center to a position on the playing surface before matching it to a nearby patch from four frames earlier. The change in position divided by four estimates motion per frame. A new rock initially has zero estimated speed.

> **Explain like I'm 5** Try nine routes in your head, then pick one that leaves room to turn again.

At 20 frames per second, four frames pass in 0.2 seconds. The planner projects 18 frames, or 0.9 seconds, into the future. It allows four frames for the command already on its way, four frames for one of eight directions or coasting, and ten frames for the ship to slow down. Nearby meteors, the distance from a central resting point and the cost of moving help it choose a route. When rocks overlap, their patches can merge and the motion estimate can be wrong.

> **Explain like I'm 5** A stopwatch can keep running while a slow screen catches up. Check both clocks before comparing pilots.

The local runner divides game seconds by elapsed playback seconds. It excludes loading time from that ratio. The dashed line in the chart marks the minimum 0.95×. Compare runs at the same duration and settings, with both seeds passing. The best reading is the largest score observed during the episode. The final reading is the score at the end. A drop in sampled scores suggests a restart, but two readings can miss an intervening restart.

The exported v38 agent survived the full ten minutes in one life on both seeds. It reached 7,194 points on each, within six points of the 7,200 available before startup time. Playback was 0.997× on A and 0.955× on the B retry. The original B attempt scored the same at 0.935× and is excluded. All three attempts logged zero action errors. Keep v38 as the specialist for this game. The comparison with v36k remains provisional because no control pair passed the playback cutoff on both seeds.

| Run | Minutes | Best points A / B | Final points A / B | Speed A / B | Qualified seeds |
|---|---:|---:|---:|---:|---|
| v38_control_2m | 2 | 812 / 564 | 368 / 325 | 0.822 / 0.815 | None |
| v38_control_retry_2m | 2 | 606 / 682 | 1 / 308 | 0.834 / 0.79 | None |
| v38_probe_2m | 2 | 1433 / 1433 | 1433 / 1433 | 0.998 / 0.997 | A, B |
| v38_matched_2m | 2 | 652 / 493 | 538 / 221 | 0.52 / 0.547 | None |
| v38_probe_10m | 10 | 7194 / 7194 | 7194 / 7194 | 0.997 / 0.935 | A |
| v38_probe_retry_10m | 10 | — / 7194 | — / 7194 | — / 0.955 | B |
| v38_matched_retry_2m | 2 | 667 / 702 | 58 / 478 | 0.562 / 0.525 | None |

![Far From Ground Control scores and playback by seed](images/v38.png)

Run from the competition folder after setup. Use the same launcher for the control and the candidate. Set the list in the loop to just the exported specialist to reproduce its ten-minute pair. The Windows settings below select six logical CPUs and request a one-millisecond timer while the Python process runs. Choose a fresh output folder for every repeat.

~~~powershell
$py = 'E:/envs/kaggle/Scripts/python.exe'
$launch = @'
import ctypes
import sys
import psutil

process = psutil.Process()
process.cpu_affinity([0, 2, 4, 6, 8, 10])
process.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
sys.path.insert(0, 'gga_eval')
import run_suite
from gga import browser

ctypes.windll.winmm.timeBeginPeriod(1)
browser.CHROMIUM_ARGS.extend([
    '--disable-frame-rate-limit',
    '--disable-gpu-vsync',
    '--use-angle=d3d11',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    '--num-raster-threads=4',
])
run_suite.main()
'@
& $py -c "import pathlib,json; p=pathlib.Path; nb=json.loads(p('notebooks/v38_probe.ipynb').read_text(encoding='utf8')); p('gga_eval/runs/check_v38_agent.py').write_text(''.join(nb['cells'][2]['source'][1:]),encoding='utf8')"
$minutes = 2
foreach ($agent in 'v36k_perfect.py', 'gga_eval/runs/check_v38_agent.py') {
    $name = [IO.Path]::GetFileNameWithoutExtension($agent)
    $out = "gga_eval/runs/check_v38_${name}_${minutes}m"
    & $py -u -c $launch --agent $agent --games far_from_ground_control --seeds a,b --minutes $minutes --frames-every 1 --out $out
    if ($LASTEXITCODE -ne 0) { break }
    & $py gga_eval/gate.py run $out
    if ($LASTEXITCODE -ne 0) { Write-Warning "Exclude failed episodes in $out" }
}
~~~

Inspect both seeds’ scores and speed before increasing `$minutes` to 10. If playback falls below 0.95× or the run reports an action error, retry the failed episode and keep its original result for diagnostics.

## V39 series — reading the Sopwith Back scoreboard

> **Explain like I'm 5.** Imagine writing down your highest score on one slip of paper and your score when the timer rings on another. If you lose points while playing, the slips show different numbers.

Sopwith Back can subtract points during an episode. The local evaluation records the highest score observed. For the two-minute v38 control on seed B, the peak was zero and the final reading was −1,200. V39 ended at zero on that seed and also peaked at zero. Its higher final score earned no improvement on the benchmark. On seed A, the control peaked at 200 and v39 at zero. Across those two seeds the mean peak fell from 100 to zero.

![Peak and final points for qualified Sopwith Back episodes](images/v39.png)

### Terms and techniques

> **Explain like I'm 5.** Give each player a turn on the same two levels and let the game clock run at the same pace.

A **matched seed** fixes the game’s starting random input for a comparison. Compare A with A and B with B across agents, using the same game duration and browser settings. Two seeds can disagree. Report the individual differences before interpreting their average.

> **Explain like I'm 5.** If a game clock advances 95 seconds while your stopwatch advances 100, the game is running a little slowly.

**Playback speed** is the ratio of elapsed game time to episode wall time. The cutoff is 0.95×. The first control on A ran at 0.549×. For the matched repeats, the local runner used a high-resolution Windows timer and software compositing. The control then ran at 0.954× on A and 0.950× on B. Both qualify as measured. The first run remains in the ledger.

### Reproduce the comparison from the results

From the competition folder, run the commands below. The first command displays the measurements, including excluded attempts. The second regenerates the chart from the ledger. Each dot shows one completed episode that met the cutoff.

~~~powershell
Import-Csv v39_results.csv | Format-Table run,seed,minutes,raw_best,final,speed,qualified
& E:/envs/kaggle/Scripts/python.exe guide/build/make_diagrams_v39.py
~~~

### V39b and keyboard focus

> **Explain like I'm 5.** When two windows are open, you click the one you want before you type.

**Keyboard focus** determines which part of the browser receives a keypress. V39b added an explicit focus click. The run logs contain four such clicks on each seed. In two minutes, its peak scores rose to 1,000 / 700 from v39’s 0 / 0. The matched v38 control scored 200 / 0, giving v39b a mean gain of 750 peak points against the control. Final scores of 400 / 0 show how far each episode ended below its peak. The two episodes had zero action errors.

The game’s calibrated reference is 1,400 points and the calibrated floor is zero. The benchmark expresses the peak relative to that range. For seed A, 1,000 ÷ 1,400 gives 0.7143. For B, 700 ÷ 1,400 gives 0.5000. These are scores for individual local episodes. The public competition score covers additional games.

### Why we kept v39b after ten minutes

> **Explain like I'm 5.** A longer turn gives both players more chances to earn points. Give them the same time and compare their highest scores again.

The ten-minute v38 control peaked at 400 on A and 700 on B. V39b reached 2,900 on both, gains of 2,500 and 2,200. It finished each episode at 2,500. All four runs passed the playback cutoff with zero action errors. The confirmed gain on both seeds is the reason to keep v39b for this game.

The calibrated score stops at 1.0000 when the peak reaches the reference of 1,400. This caps both v39b episodes at 1.0000, while the matched control earned 0.2857 and 0.5000. Keep the raw readings when comparing future versions so that further gains above 1,400 remain visible. Test additional seeds if you need to estimate how often the agent reaches that level in unfamiliar starts.

## V40 · Star Crasher

> **Explain like I'm 5.** A spaceship with a broken solar panel cannot charge its battery. Click to fix the panel, give the repair time to finish, then open the panel so it can collect energy.

The v39b control relied on its existing general policy for this game. V40 recognises the phrase “quasi-3d space lane” in the game description and uses four clicks. It dismisses the opening screen, waits three game seconds, begins the repair, waits thirteen seconds, ends the repair and deploys the panel one second later. It then sends only skip actions, leaving the game to update the dashboard. The elapsed game clock determines when each action is due. An index records which of the four buttons to click next and prevents duplicate clicks across consecutive screenshots.

### Reading progress from the dashboard

> **Explain like I'm 5.** If the dashboard shows three numbers, add them together to make a single number you can follow.

The local reader adds energy, fuel and parts. A **peak** is the largest sum seen so far. A **final reading** is the sum at the end. Star Crasher has no native score, and the local evaluator has no calibrated reference for this game. For instance, a peak of 255 is a sum of gauge readings. It does not tell us which gauge contributed how much or whether the agent finished the game.

### Comparing the two-minute runs

> **Explain like I'm 5.** If one spaceship gets two minutes to charge and the other has to stop after forty seconds, the batteries have had different amounts of time to fill up.

Both v40 seeds reached a peak of 255 and finished at 255 after 120 game seconds. Each recorded four clicks and 595 skips. On both traces, the first positive gauge sum was 4 at 18.2 game seconds, one second after deploying the panel. It reached 255 at 69.2 seconds. The v39b control peaked at zero on both seeds, but its real-time limit cut the trials short after 43.75 and 36.65 game seconds. The control ran at 0.141× and 0.117× playback, and the candidate ran at 0.753× and 0.773×. All four missed the required 0.95× speed, so the observed increase of 255 on each seed is diagnostic. There is no eligible paired score change at this duration.

![Star Crasher playback by run and seed with the qualification cutoff](images/v40.png)

To inspect the measurements and regenerate the chart, run these commands in the competition folder.

~~~powershell
Import-Csv v40_results.csv | Format-Table run,seed,raw_best,final,game_s,speed,qualified
& E:/envs/kaggle/Scripts/python.exe guide/build/make_diagrams_v40.py
& E:/envs/kaggle/Scripts/python.exe guide/build/build_guide.py
~~~

### Confirming the ten-minute gauge reading

> **Explain like I'm 5.** Watching both spaceships for ten whole minutes lets us check whether the battery reading lasts. To see how much the new pilot helped, the old pilot needs the same chance.

The first ten-minute trial stopped when another game began running on the same machine. Seed A last reported 255 at 124.2 game seconds, and seed B never started. The hardware-rendering attempt also stopped before the evaluator saved an episode. Neither attempt produced a playback measurement. On a fresh run with Intel UHD graphics, seed A completed the two-minute screen at 0.998× and finished at 255. The ten-minute runs then completed 600 game seconds at 0.971× on A and 0.986× on B. Each used four clicks and 2,995 skips, recorded zero action errors, and finished at its peak of 255. Both passed the 0.95× cutoff. The two seeds show the candidate can sustain this gauge sum, but estimating the gain from changing the pilot still requires a v39b control that meets the same cutoff.


## V41 · Reusing a queued turn in Backspace Figadore

> **Explain like I’m 5.** When the pilot is already turning left for exactly as long as you want, you can let that turn finish.

The input queue tells the agent which keys will be held on future frames. V41 checks whether that queue already covers the entire next four-frame decision interval before sending a skip. It continues to aim on every observation. A late reply can leave a turn active for four additional frames.

On Intel UHD, v37d and v41 both scored 60 on each seed and completed 120 game seconds with zero action errors. In each v41 episode the number of input sequences fell from 592 to 446, and all 599 decisions retained the control’s event and steering metadata. Playback changed from 0.835× to 0.698× on A and from 0.703× to 0.773× on B. Neither pair cleared 0.95×. V41 did not advance to ten minutes.

![Measured Figadore playback by policy and seed](images/v41.png)

To reproduce the check, run the two exported agents with the same hardware renderer, game, duration and seeds, one at a time. Compare the saved playback and input counts in v41_results.csv. A lower sequence count alone cannot establish faster playback.

## V42 · Recovering delayed Chromium frames on Backspace Figadore

> **Explain like I'm 5.** When a photographer pauses too long between snapshots, tapping the shutter button wakes them up without changing what happened in front of the camera.

The v37d agent already scored **450 / 450** in ten minutes on both seeds, yet stock Windows Chromium ran at **0.887× / 0.899×** because occasional screencast captures stalled for ~300 ms instead of 50 ms. The opt-in launcher `gga_eval/run_capture_recovery.py` keeps `v37d_rescue.py` completely unchanged, enables software compositing and a 1 ms Windows timer, and rearms Chromium’s screencast if a pictured frame takes longer than `RECOVERY_S = 0.040` seconds.

At `0.065 s`, seed A passed (`0.960×`) and seed B narrowly missed (`0.947×`). Tightening the wait to `0.040 s` qualified both seeds cleanly:

| Seed | Raw peak / final | Episode wall s | Total wall s | Speed (`game_s / episode_wall_s`) | Decisions matched | Byte-identical JPEGs |
|---|---:|---:|---:|---:|---:|---:|
| A | 450 / 450 | 616.3 | 634.7 | 0.973552× | 2,999 / 2,999 | 599 / 600 |
| B | 450 / 450 | 624.3 | 640.5 | 0.961076× | 2,999 / 2,999 | 599 / 600 |

Every gameplay JPEG (`599 / 599`) matched byte-for-byte; only title frame `000004.jpg` differed slightly (`mean_absdiff = 0.0048`). **Limitation:** this is a local capture-path recovery launcher and does not establish stock-browser or Kaggle gateway playback speed.

![Backspace Figadore playback by capture configuration](images/v42.png)

~~~powershell
Import-Csv v42_results.csv | Format-Table configuration,seed,raw_best,game_s,episode_wall_s,speed,speed_gate_pass
& E:/envs/kaggle/Scripts/python.exe guide/build/make_diagrams_v42.py
& E:/envs/kaggle/Scripts/python.exe guide/build/build_guide.py
~~~

### Cavebots · Why a missing score reader is not zero

> **Explain like I'm 5.** If the scoreboard is locked inside the referee's notebook, a blank page means we cannot read the number—not that the player scored zero.

Inspection of Cavebots' `main.wasm` (`14.3 MB` Go/Ebitengine build) showed only four exported runtime functions (`run`, `resume`, `getsp`, `mem`) and no JS score hooks. Active gameplay shows only `Energy`, `Iron`, and `Stone`, not the battle clock. Accordingly, `has_reader = false` and `raw_best` stays blank. Fresh serial ten-minute runs of `v34c_defend.py` (`v34c_confirm_10m_a/b`) matched the archived action traces `2,999 / 2,999` per seed at `0.999× / 0.992×` with live HUD/playfield updates throughout and the Core visibly alive at `599.2 s` (`cavebots_visual_audit.csv`).
