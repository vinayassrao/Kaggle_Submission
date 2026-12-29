# DEV game notebook

The table covers the 41 development games. Holdout is excluded. The two numbers in each column are the best raw readings for seeds A and B in separate two-minute episodes. Read across one row only. Scores use different units between games. A dash means no reading. Slow readings are shown for troubleshooting and excluded from comparisons.

The inventory uses [v10b matched episodes](v10b_dev_2m.csv). The last column includes proposed tests. Only the experiments described above the table have supporting specialist trials here.

## Experiments

### Bridge the Gap

V10b used a small colored landing marker, measured growth and released after a calculated number of frames. The target changes sides. Watching the whole screen at low resolution missed this signal. At ten minutes the raw peaks were **146 / 60** against **3 / 3** for v6. The local proxy clips at four, so keep recording distance to the landing center and raw results. [Episodes](v10b_screen_10m.csv)

### Roads

V11 found the yellow start and retry buttons and changed height to pass through gaps between red barriers. Holding a high road hit an overhead barrier. A fixed middle height with the same retry logic reached **1,660 / 2,463 m** at two minutes. Obstacle steering reached **4,758 / 3,342 m**, then **4,758 / 4,332 m** at ten minutes. The direction of improvement held on both seeds. [Episodes](v11_roads.csv)

### Gravity Golf

**Keep v13f for this game.** [Results](v13_results.csv) · [Controller](v13f_contact.py) · [Trajectory measurements](v13_trajectory.csv)

- Wait for the moving ball to settle. Seed A finished its first hole during a 63-second no-input probe. A single point there does not establish useful control. V6 and v10b reached 1 / 0. The ball joins a white circle when it lands, so detecting only isolated balls missed shots.
- Fit circles to bright outlines, remove the fitted rim, and find the protruding ball. Use the red arc to identify the goal, including tiny planets that resemble a second ball. Check for motion across observations. Use short inward and tangential shots to move along the rim. Take transfers via blocking planets when needed. Watch the dotted preview for a path running off the canvas.
- V13 scored 4 / 3 in two minutes and 7 / 5 in ten. In a separate diagnostic run 4,676 consecutive frames per seed covered the first 233.8 seconds. On A, hole eight, the second transfer approached within 70.4 pixels of the target rim and fell back. V13b increased retry power and approached within 5.6 pixels before bouncing. It cleared the hole later. Scores rose to 10 / 7. No score reader inputs are used in the policy.
- V13c bounded pointer coordinates. V13d added frozen-screen recovery and scaled some rim shots. Each reached 10 / 7. V13e changes the inward and lateral components in groups of four after eight attempts on the same goal. It finished 16 / 7 at ten minutes. Repeat **16 / 7**. Target positions changed at each completed level in the first v13e pair, checked one second after each new reader value.
- V13e stalled on hole eight twice. The last attempt began at frame 11288. Although the ball had returned close to its earlier position, intermediate pictures still showed movement. The ball vanished at 11297, one frame after release, without a new layout. This identifies a risky shot and does not prove the engine's internal cause.
- V13f checks a 25 × 25 patch across the four supplied frames before committing to a stroke. It also tries more sideways movement on small rims. Both changes were tested together. In two sequential ten-minute pairs, v13f reached **16 / 8** each time. On B the first run switched to a new marker and an eleventh planet at frame 10889. The reader recorded eight holes at 545.2 and 545.4 seconds respectively. Play continued on hole nine until timeout. [Contact trace](v13f_contact_trace.csv)
- Both seeds remain development examples. No calibrated score or cross-game gain is claimed.

### Fat Kids Trampoline

**Keep v12b for this game.** Each knockoff earns one point and falling costs five. Control both players, one on each half. Track the dark labels above them because other figures share their colors. Find the black trampoline, measure position as a fraction of its width from the nearer end, turn inward inside 6.5% and back outward past 42%. Send five-frame horizontal holds followed by release. Missing labels trigger inward movement. This assumes the players stay on their own sides.

- First movement probes showed that a short tap moved little. A sustained hold built speed and motion continued after release. The narrow 9–22% patrol scored 1 in 60 seconds. The wider 6.5–42% patrol scored 2 in 90 seconds. Different durations prevent a clean width comparison.
- On the wider path with seed A for 90 seconds, continuous up and continuous down each scored 0. Keep horizontal control as the default. Test timed vertical movement separately.
- V12 reached 3 / 1 after two minutes. At ten minutes it reached 12 / 7 twice. The original v6 scored 4 / 5 and its later repeat 1 / 1. The proxy clips at 4. Both original v6 and v12 therefore had a normalized ten-minute mean of 1.0.
- Both v12 games stopped scoring while labels remained visible on the game-over screen. V12b watches the exact image during patrol and sends Escape after 1.5 seconds without change. It restarted at 405.2 / 444.6 seconds. The next rounds reached 1 / 2 before timeout. The best scores stayed 12 / 7.
- Each first round still showed two five-point losses. Check momentum and collisions near the edge before tightening the turning threshold. Label size, image compression and players crossing halves could affect transfer.

[Probe and benchmark readings](v12_results.csv) · [Patrol](v12_trampoline.py) · [Restart fix](v12b_restart.py)

### Off Line

Use Space at the title. Stay on the starting row near the bottom to see incoming hazards early. In 50 ms images a two-frame press moved 24 pixels. Allow four frames for commands already in flight. Watch the black part of the player grow as health falls. A short detour to a small blue square can be worth the lost scoring time. A stationary player died with 18 points when an orange square came down the stripe.

V14 learned the wrong speed after the first acceleration. Its narrow filter kept reporting 12 pixels per frame when the orange squares were moving 15 and then 18. Both seeds restarted around 77 seconds. V14b accepted larger speed changes and adjusted collision margins. The first score sample above 781 was 783 at 149.2 seconds on both seeds. [Ten-minute scores](v14_results.csv) were 1,252 / 1,251 and 1252 / 1251 on repeat. The speed estimator only accepts up to 40 pixels per frame. Further acceleration may still cause misses. The Jam version has a separate layout and was left alone.

### Falling Down

The supplied build references a missing player image. The bubbles move while the hero waits for a click. Steer with a fresh mouse movement each frame. Keep the target near the second platform from the top until the first scroll. The hero bounces down, comes back up and catches a platform from below. Red platforms bounce normally and green ones give a stronger bounce. Scoring comes from fast downward movement while the scene scrolls.

On B the platform near x=737 leads to a crossing toward x=975. Aiming at the centre scored 22. Starting early missed the departure and scored 8. Waiting for scrolling to settle restored 22. With a wider edge offset and a 28-frame target lock, B reached 71. The two changes were tested together. Alternate with the centre strategy on retries. [V15e](v15_results.csv) reached 99 / 71 in ten minutes and 99 / 71 in the notebook repeat. Further work could estimate horizontal position from the motion history. These seeds do not establish performance on unseen layouts.

### Jam Off Line

Use arrows even though the title mentions WASD. The Jam brief identifies the working controls. Take the centre 640 pixels in both dimensions around the 512-pixel board and retain the 64-pixel margins. The geometry matches v14b without scaling. Reuse the lateral planner, orange speed estimates and healing decisions. The [Jam reader](v16_results.csv) measures ticks, unlike the host display. V6 scored 518 / 891 at ten minutes. V16 reached 14,521 / 12,277 in a single ten-minute pair. Both capped at one. Healing was included throughout and its separate contribution remains unknown.

### Asteroid Capitalist

Keep v17f. The title and end screen share Play. Click it immediately, hold the left button to fire and steer independently with WASD. Pair the red wing panels before predicting where to aim. Estimate the arrival of blue shots from their orientation. On the left flank, avoid collisions with passing hulls as well as shots. Remain near the top or bottom when safe. Crossing the centre repeatedly cost lives.

The three-decision drift model (v17c) lost to simpler avoidance at ten minutes. The pickup route (v17d) repeatedly chased an icon near x=1047 in traffic on B. V17e limited the search to the nearer part of the board and aimed at the large ship using both wings and its roughly 210-frame vertical cycle. V17f changed patrol direction selection. Its two-minute B peak was identical to v17e at 2,570, but its ten-minute peak went from 4,780 to 8,370.

The [trace](v17_progress.csv) shows v17f at 5,040 / 5,120 before a 3,250 jump at 388.2 / 385.2 seconds. A plateau during this fight is normal. Keep firing. The [notebook repeat](v17_results.csv) reproduced 8,290 / 8,370. Local timing and the two known layouts limit the inference. Detection assumes 1600 × 1000 and the observed palette.

### Stay Off the Line

Choose v18b. Space starts and retries. WASD taps move on an 8 by 49 grid. Brown line heads move, orange trails persist and fade. Avoid both, with extra room for heads to turn. Two taps per decision reach column 24 quickly. The middle gives good points without waiting near the spawn area. No cuts were necessary in these tests. The benefit of K and L is still unmeasured.

V18 sometimes counted a key press twice because its effect was already visible. Moving each press away from the observation boundary made 5,864 out of 5,864 predicted positions match the next active observation on the first long pair. V18b gave up A's 37,986 peak but lifted B from 12,246 to 18,902. It repeated 20,955 / 18,902 in the notebook. The local cap is 1,254 so there is no gain in ten-minute normalized score over v17f.

[Paired runs](v18_results.csv)

### Lovely Drive

Keep v19f. Hold S to get moving, then pulse it for half of each four-frame control period after 320 frames. The car is reversing, so distant road curves show ground already travelled. Fit the nearby yellow centre line. Use its slope and its extrapolated position at half screen height to steer. Correct for the previous turn still in flight. Send both matching controls together (A and left, D and right) so a release cannot interrupt a remaining steering key.

V19d and v19e both looked as good as v19f in two minutes. A later bend on A exposed both. V19f also adjusted the gain and neutral zone, so the paired key change was not isolated. The recorded distance was 1,916 on both seeds in both ten-minute pairs. No further crash overlay appeared after launch in the repeat. The reader rounds down and the proxy caps at 2.

[Paired runs](v19_results.csv)

### Ranger Down

Keep v20d. The island scrolls beneath the player. At 1600 × 1000, sample the 160 × 160 pixel art at pixel centres, split light and dark at the midpoint of the observed brightness range, then count dark pixels per tile and in each upper half. The header indicates a visible map. Counts depend on this rendering. Space confirms prompts. Tap a single WASD direction for 50 ms and wait eight frames between decisions. Compare the inner seven rows and columns before accepting movement.

V20 guessed that a ranger blocked movement. B eventually reported a fictitious position 157 tiles east. V20b verified the shift. B restarted around 173 seconds and kept obsolete walls. V20c reset after a changed, foggy map following multiple prompts, or 36 updates without map growth. B produced 48 ruin interactions against 24, yet still peaked at 16 items. V20d rewards edges with more unseen neighbours and raises the ruin search limit from six to twelve. B rose to 31 while A stayed at 26. These changes were tested together. The exported notebook repeated 26 / 31 at ten minutes. Avoid spending inventory at huts when optimizing this local measure. It cannot tell us whether the player finished the game.

A two-minute check on C reached seven. The map grew to 1,229 known tiles, but the agent made only two ruin interactions, both in the last twenty seconds. A and B made 16 and 10. The ten-minute follow-up below explains the slow opening. [Combined runs](v20_mixed.csv)

C first searched ruins at 114.6 s, reached the reference at 164.2 s and peaked at 27 by 308.2 s. At 3.8 s the ranger prompt triggered a spurious reset from 73 to 54 known cells. V20e checks overlap after shifting by the requested step. This preserved 80 cells and reached ruins at 99.8 s. It still took until 199.2 s to reach 12, then peaked at 24. Keep v20d with this known reset risk. The changed path traded a faster start for a lower peak on C. A and B kept their scores and times to reference.

[Three-seed check](v20e_results.csv) · [Paired runs](v20_results.csv)

### Tir

Choose v21d. Down scans and brakes, Up sets velocity in the current direction, and each horizontal tap turns 30 degrees. Fly north, scan every 40 frames and immediately restore thrust. Estimate displacement from about ten pixels per frame. Visit off-axis bodies near the probe row by turning three taps, reversing with six, and making three final taps back to north. Account for the return distance during those final taps. Use the height to estimate the radius of a clipped disc.

V21 kept pressing Down after the win at 490.2 seconds on A. The counter rose from 311 to 16,511. Reject that pair despite its clean action log. V21c checked for a blank star field and ended at 311 / 16. V21d made 9 / 11 side trips and reached 319 / 20. A won later at 534.2 seconds with 19 discoveries and a single bonus. B made 20 discoveries. No score reader or map data goes into the agent. Detour detection assumes the practice screen size. A blank sky suppresses regular scans.

[Paired runs](v21_results.csv)

### Shapeblocks

Keep v22h. Each successful drop adds nine. Match the coloured piece to a grey silhouette. Send press at source, move with the button held, then release at destination. Each step lasts one frame. Combining movement with release yielded zero. Queue up to 64 pairs and wait for the board to settle. Estimate grid width from hole count and the previous grid. Sample each cell at the same 36 by 36 positions. Rank pairs by Dice overlap, avoid reusing a cell and remember failed pairs.

V22 stalled at level 8 with two similar outlines. Grid alignment fixed that. V22d missed a thin last piece on each seed. V22e compared recurring background tiles across the whole board and hurt the two-minute result. V22f limited that work to six remaining pairs on larger grids. V22g kept thin edges when at least two other tiles differed by over 16 intensity units in a channel. It reached level 47 on A and got stuck with seven pairs. V22h switches at the larger of six and the squared column count divided by twenty, rounded down. Both seeds reached 23 columns and kept scoring through the last reading. The 400-pixel background period assumes a 1600-wide viewport.

[Paired runs](v22_results.csv)

### Hyperspace

Keep v23. A click starts play or moves the green ball between rings at the same angle. Read the yellow GO prompt separately. Use the larger green blob near the rim to identify the active track. Measure red and blue circles relative to each orbit centre. Compare consecutive images to estimate direction. When red motion is uncertain, test both directions. A hazard within 29 simulation ticks warrants a switch if the other track buys more than three ticks. Take a near blue pickup on the other ring only if that ring is predicted clear for over 38 ticks. Wait through the pending click before switching again.

Closely spaced red objects on opposite rings can defeat a single switch. V23b planned a path across both rings but often waited until only one frame remained. It fell to 8 / 17 at two minutes. V23c used a five-frame decision window and scored 32 / 13 at two minutes, then 35 / 18 at ten. Keep the simpler policy. The first long v23 pair recorded 88 / 83 avoidance inputs and 25 / 26 pickup attempts. An attempted pickup does not guarantee collection.

The counter includes enemies leaving the arena during the ending animation. The first v23 ten-minute screenshots showed active scores of 43 at frame 9460 on A and 39 at frame 10816 on B. Treat those as lower bounds. The evaluator recorded peaks of 46 / 40. This game has no normalized local score.

[Paired runs](v23_results.csv)

### Domination

The brief assigns both sides to the agent. The reader measures player one’s share, rounded up. V24b deliberately limits player two’s growth. The displayed 100% represents 398 of 400 cells on A and 397 on B. When both sides maximized their own immediate gain, player one scored 48% and 58%.

Close the instructions, wait one second and sample the centres of 400 squares. Compensate for dimming at setup, group similar colours, read the brighter player header and choose different corner colours. For each legal colour, simulate the change on a copy of the observed board. Count the extra connected cells reachable from the starting corner. Break growth ties by colour population. Stop when no legal colours remain. The agent uses the 1600 by 1000 practice layout and never surrenders.

[Paired episodes](v24_results.csv)

### The Rainbow Is Right There

The local reader counts all gold collected, including spent coins. V23 collected 156 / 157 automatically. V25e reached 5,339 / 5,284. The combined v25f notebook repeated those results and Domination’s cooperative scores.

Open the shop, distinguish enabled pink buttons from tan ones and count filled flags. The row shifts when a purchase completes the upgrade. Look 14 to 47 pixels below the button and sample flags 24 pixels apart. V25c missed orange Sparkle and blue Gallop markers. V25e treats a channel spread above 65 as filled. This assumes the practice shop layout.

Buy Sparkle (S) for more value per coin and Mane (M) for faster arrivals. Follow SMMSMSMMSSMMSMSMSMSS by reading the levels before each purchase. Then buy Gallop. V25e completed the two income rows after 264.8 / 268.4 seconds and Gallop at 307.4 / 311.6 seconds. Hold off on the final purchase to keep collecting gold.

[Paired episodes](v25_results.csv)

### Nine Lives

V26 reached 50 / 70 at ten minutes against 0 / 1 for v25f. The peaks occurred at 234.2 and 353.2 seconds. Dense groups of dogs can still end a run. Scores are local raw cheese counts.

Press Space on the menu. Resize the top 900 pixels of the 1600-wide screenshot to 960 by 540. Find green eyes, yellow cheese and dogs using red bodies and white eyes. Project observed motion through the input delay. Compare 81 paths over eight then sixteen frames, aiming within 24 pixels of the cheese. Penalize near misses below 57 pixels, especially below 37. Replan at the next observation.

[Paired episodes](v26_results.csv)

### Super Bunny

Both seeds reached the completion screen and 13,500 points from a zero baseline. The practice build starts on the last stage. Both showed the same shelf timing, so these results establish repeatability on that layout only.

Press Space and measure the green shelf beneath the fish. Estimate elapsed movement from its height. Search safe landing times for five hops, including the four-frame delay, ten-frame jump and forty-frame eating animation. The observed phase was four on both seeds and the calculated landing ticks were 21, 59, 96, 177 and 255. The score first appeared at 14.2 seconds in the short tests. It commits to the sequence once and cannot retry a missed jump. Revisit the stage geometry if the viewport or opening level changes.

[Paired episodes](v27_results.csv)

### Lost Parents

Keep v28b. The exported notebook agent peaked at **47 / 45** parents found on seeds A / B in ten minutes, up from **0 / 9** for v27b. Both pairs passed the speed and action checks. These are local raw peaks within a round. There is no calibrated reference for this game.

Each child describes a parent. Start the round and switch to the flat overhead view. Use the printed widths of words in the speech bubble to read hair, shirt and shorts, including the reworded hint after a mistake. The matcher uses these three features, leaving the parent label out of the ranking. Start with shorts and check for a plausible head and torso above or to either side. Click inside the color patch, wait for the reply and avoid repeating a location for the same clue. Three misses force a skip. Successive skips cost more time, so early accuracy matters.

At two minutes v28 scored **17 / 24**. Its water boundary cut into the sand, excluding some dressed figures, and its color filters missed swimmers. Moving the boundary to screen x=830, adding underwater colors and penalizing contradictory shirts helped v28b reach **33 / 30**. These changes were tested together. The short v28b traces had no explicit skip-button clicks, but forced waits still occurred. Overlapping bodies and similar clothing remain difficult. The reader assumes the current 1600 × 1000 layout and font. Other game briefs route to v27b.

[Paired episodes](v28_results.csv)

### Protect the Base

Keep v29. At ten minutes the notebook export earned **294 / 294 gold** on seeds A / B versus **0 / 0** for v28b. The short test earned **54 / 54** in two minutes. All six local episodes passed the speed and action checks. There is no calibrated reference, so these are raw gold totals.

The hero needs to finish each enemy before it reaches the wall. In the opening frame the first enemy was already at the wall. Move down and left together, then use Backspace to push it back into the lane. Press and release Space repeatedly to secure the first gold. The first increase was visible in both short traces at 4.2 seconds.

Move up one step outside attack range so the next enemy keeps moving straight. Find its dark green bar and allow for the four frames between a screenshot and the next action. When close, step left and tap Space twelve times, moving down during five taps to stay in range. Repeat, climbing higher after each win. Once at (312, 76), stay still and alternate one frame of Space with one frame of release. Standing lower can trigger a sidestep. Holding Space would lose the repeated releases that deal damage.

Both ten-minute runs entered guard mode at 24.8 seconds. From 26.2 to 598.2 seconds, the reader recorded one more gold every two seconds. The policy uses the brief and screen at runtime and delegates other briefs to v28b. It estimates hero position by counting taps and assumes the tested opening, resolution and timing. A dropped move or changed spawn location could break the pattern. If the score stalls, check the enemy bar, hero alignment and press/release timing first.

[Paired episodes](v29_results.csv)

### Space Invaders Reimagined

V30 tied v29 at **wave 5 / 5** in ten minutes. The first readings of wave 5 came at 481.2 seconds on both seeds versus 493.2 / 488.2 seconds for v29. Keep the simpler two-action route for this brief. There is no normalized reference or measured score improvement.

The local reader counts waves reached. A new one starts after just over 120 seconds, regardless of kills. The sixth needs more than 600 seconds after starting. A two-minute run cannot distinguish survival through the second wave, so both tests used ten minutes.

Find the pale enabled button inside the loading panel and click it. Confirm it disappears, move left for 80 frames and release to settle on the submerged slope. Incoming shots dissipate near the surface. Both traces used one click and one movement sequence, versus 859 / 847 non-skip replies for v29. Neither agent prevented the eventual Game Over on either seed. This route relies on the tested panel geometry, terrain and wave timer. It does not solve a ten-wave playthrough. Other briefs still use v29.

[Paired episodes](v30_results.csv)

### Theos Escape

In Theo’s Escape, the v31b notebook export reached **room index 10 / 10** versus **1 / 1** for v30 in ten minutes. V31 reached **3 / 3** in two minutes. Each result is a raw zero-based room index. The final room is index 19.

The opening room visibly changed while the old reader still reported zero. The controller is scoped inside onload, so the old global lookup found the canvas. The local evaluator now observes the room index saved on each transition. The original control run was interrupted and excluded. Historical zeros in the inventory are unreliable. Both accepted controls and both candidates used the corrected reader. No game asset changed.

Space starts a room. The hero runs automatically and jumps on ground or wall contact. Wall jumps reverse direction. For practice, we searched possible jump times offline against the local game physics, comparing routes by duration and testing their key and door contacts. The agent uses the gray hint panel to synchronize a sequence of taps. A changed panel selects the next route. The notebook has no access to the evaluation reader. Both long traces reached index 10 at 556.2 seconds after ten traversal sequences. The policy stops there. It depends on the fixed practice rooms, prompt layout and 20 fps input timing, and a missed jump can derail the sequence.

[Paired episodes](v31_results.csv)

### Rogue Reversal

V32 earned **5,996 / 5,996 steps** in ten minutes versus **143 / 143** for v31b. Both policies scored 1.0 on the local proxy because it clips at eight steps. The patrol maximizes the visible step counter and leaves the first quest unfinished.

The first button moves forward, the second backward. Check both dark double chevrons. Starting in row 1, walk back twice to row 3, then three steps each way between rows 3 and 6 to stay clear of the boundaries and avoid the bat dialogue. One frame down and one frame up gives ten steps per second after startup. The evaluator counts steps regardless of quest progress. No external controls are needed.

All accepted comparisons use stylesheet-v2 and [software compositing](gga_eval/run_css.py) on this CSS game. The local launcher requests 1 ms Windows timer resolution temporarily and leaves input timing, the game clock and validation unchanged. The first control pair ran at 0.948×. An uncapped GPU presentation trial passed short patrol tests but its long controls hit the wall limit. Exclude both control pairs. The software controls passed at 0.950×. The notebook export ran at full speed on both seeds. Do not use this launcher for games requiring hardware WebGL.

[Paired episodes](v32_results.csv)

### Backout

V33 reached **4,158 / 6,142** at ten minutes versus **227 / 304** for v32. The same specialist reached **4,158 / 1,784** in two minutes. These are raw peaks with no normalized reference. All six tests used the corrected reader and software renderer.

The old reader stayed on loading even as the display showed points. It observed the audio object. The local scoring hook now observes the shared score and high score across retries. The agent never sees that object.

Tap Space on alternating frames to start, retry and sustain the boost. Find the gray ball center at half resolution and use the shade of green to infer paddle direction. Predict the ball’s first crossing on each axis from successive frames, reflecting its position at the opposite boundaries. Allow four frames for the previous input to run. Steer away when a crossing threatens a paddle, avoiding a direction flip near a corner. When tracking fails, keep boosting. Screen shake, abrupt reversals and fast collisions still cause misses. Seed B’s late high score shows why a short peak alone is noisy.

[Paired episodes](v33_results.csv)

### Cavebots

Both v34c notebook runs showed a living Core at the last sampled frame, 599.6 seconds into each ten-minute episode. V33 showed **05:34** on both defeat screens. The host score reader is missing and the standard gate excludes these episodes. The table shows elapsed time between the first and last sampled resource bars in a continuous sequence. These measurements include any delay before the defeat screen and are not game scores.

V33 went into settings before entering play. Its first defeat displayed easy difficulty and 334 seconds of battle time. V34 clicked Play directly and searched the starting grid for green blocks containing bots. It nearly exhausted energy. V34b used Q on an excavated purple site for a generator. The next turret attempt needed five energy and ten iron and failed with insufficient resources. V34c prioritized iron, attempted W on prepared sites and moved the Core west behind the defenses. The later frames show defenses and a surviving Core. No restart or victory was observed for v34c.

The timed opening depends on the starting layout and camera. The screen policy checks the menu and resource bar, then uses the initial tile positions and later color detection. Bot contents and construction success can vary. These two seeds showed similar layouts. The visual audit checks all sampled resource bars and does not access the withheld clock. Blank score fields are intentional.

Static inspection confirmed `main.wasm` (`14,311,304 B`, SHA-256 `f4b41f48dbe8b2b278db62e3baf2ef9cf39cf01282b35d2fddf9c1037243d21c`) is a Go/Ebitengine WASM bundle exporting only `run`, `resume`, `getsp`, and `mem`, with zero score hooks in `index.html` or `wasm_exec.js`. `creepBaseLevel` and `creepsEvolutionRate` remain unexported on the Go heap, so `has_reader = false` (`raw_best = null`) is kept honestly per `gga/state.py`. Fresh serial ten-minute runs of `v34c_defend.py` (`v34c_confirm_10m_a/b`) reproduced `2,999 / 2,999` identical decisions per seed against archived `v34c_defend_10m` at `0.999001× / 0.992392×` (`total wall_s = 618.3 / 623.1 s`), `0` errors, live resource-bar and playfield updates in every 200 s third, and the Core + turret visibly alive at `599.2 s`. **Visually confirmed survival on A/B; numerical qualification unavailable.** [Visual audit](cavebots_visual_audit.csv)

[Paired episodes](v34_results.csv)

### Dodge That Shit

The v35d notebook export survived **64.0 / 99.3 seconds** at best in ten minutes. Both runs passed at 0.995× with zero action errors. The v34c control failed the speed gate at 0.915 / 0.901. There is no valid ten-minute control comparison or normalized reference.

Learn a silhouette from a single falling object, then match it across two pictures to separate overlapping threats. Measure their vertical speeds, forecast when their boxes overlap the player row and plan a reachable left, right or stationary move. A gray background confused the v35 player mask. V35b used red minus blue contrast and a half-pixel grid. It kept repeating one failure on A. V35c switched sides and clearance on restarts, lifting A from 13.9 to 63.9 seconds in two minutes with B unchanged at 61.8.

A hit reloads the game. In the v35c long B trace, dozens of consecutive right commands left the player at the center. V35d explicitly released keys after two stalled observations and narrowed the clearance options. The release fired five times on B. Avoid treating any individual adjustment as the sole cause. The control, v35 short and v35c long pairs failed validation on at least one seed and are excluded from the table. The table uses the software renderer. Other briefs go to v34c.

[Paired episodes](v35_results.csv)

### Captain Katamov

The original v36 series selected v36h, since superseded by v36k. The notebook export reached 8,900 / 8,900 at ten minutes with no action errors and playback at 0.962× / 0.959×. Both seeds cleared four levels. That version stopped at level five. The only accepted two-minute pair is v36g at 8,900 / 6,000. These are raw episode peaks from different policies. The control failed the speed check, so there is no validated improvement estimate.

Read the brief, then detect the heading and the short centered completion prompt on a quarter-size grayscale image. Only this route expects the 1600 × 1000 view. Sequence durations are in 20 Hz frames. The camera follows the ship. Hold Space to drop charges at tile centers. Double back on the central path, turn right and escape. On level two, teleport as controls unlock and reverse below the server. On horizontal lanes, mine both exits but leave the server available until a virus appears. Later stages delay that maneuver by one second per stage. The spawn server varies, so a sound route can still lose.

The v35d control had no accepted pair. A reached 1,100 and all three B attempts fell below 0.95×. No calibrated reference or matched gain is claimed. v36 was an offline draft. In slow two-minute diagnostics, v36b reached 3,100 / 3,100 and v36c–e reached 6,000 / 6,000. The five-frame first press in v36e still planted on the server. A two-frame pulse in v36f left it intact and produced 8,900 / 6,000. At ten minutes v36f reached 8,900 on each seed, but B ran at 0.947×. These incomplete or slow pairs are excluded.

In the v36f A trace a transient alert replaced the level-complete prompt after the 114 s attempt. The HUD showed two offline and 1,100 points but no new sequence followed. v36g tries the next route after 12 s without a prompt and lets a loss panel settle for 2.5 s. Recovery is a guess. A visible loss resets the route. The policy uses screen prompts and elapsed time, with no score reader or game internals at runtime.

v36g had a valid short pair, but the ten-minute A runs were too slow (0.941×, 0.943×, 0.947×). The first route often ended in a collision on the right server. v36h adds a six-frame left turn at frame 50 to double back at the bend. Its short pair scored 6,000 each but B ran at 0.949× on all three attempts. At ten minutes the 41 / 36 stage-one starts led to 41 / 36 stage-two sequences. A first recorded 8,900 at 436.2 s and B at 516.2 s. Both kept issuing sequences through 595.8 s. The next opportunity is the fifth stage, where the first virus has more possible spawn points.

[Paired episodes](v36_results.csv)

#### Five-level finish (v36i–k)

Use v36k for Captain Katamov. Both ten-minute notebook runs cleared all five levels and ended at the maximum 13,000 points, up 4,100 per seed from v36h. Seed A first showed 13,000 at 196.2 s and B at 341.2 s. The victory detector confirmed the end screen at 200.4 s and 345.0 s. Playback was 0.982× / 0.971× with zero action errors. The two-minute peaks were 6,000 each, so short episodes missed both wins.

A perfect level awards 100 points per disconnected user, 200 more per offline user at completion and a 500-point clean bonus. The five maps have 2, 5, 8, 8 and 12 users. With no infections, cumulative scores are 1,100 → 3,100 → 6,000 → 8,900 → 13,000. The last screen showed 12 offline and zero infected on both seeds.

v36i keeps the first bend and the middle routes from v36h. On the second map, turn back over the bridge to the lower pair, teleport facing north and mine the three upper junctions. This avoids relying on the virus spawning at one particular server. On the last map, disable a central server, teleport east and place charges on either side of the long upper lane. Two possible spawn sites are trapped in the same section. The last cut lands just after the virus appears. A different spawn can still cost an attempt.

v36i could restart after a win. v36j checks the victory banner, field widths and zero digits before holding the end screen. v36k also checks the shape of the thousands digit so a lower score ending in three zeros cannot pass that test. The detector uses the 1600 × 1000 screen and the English prompt layout. A hidden alert can cause a speculative advance, as on A at 108 s. The confirmation check rejected that attempt and play resumed. The policy reads no private game state.

The ten-minute comparison uses the previous validated specialist v36h on the same seeds. These are local raw scores on two DEV seeds. There is no calibrated normalized reference, and results on other seeds or display layouts are unverified.

The old v35d control, v36i ten-minute pair and v36j two-minute pair each missed the 0.95× playback requirement on at least one seed through three attempts. They are excluded. v36j and v36k tied at 13,000 on both accepted long runs. The reason for choosing v36k is its stricter finish check.

[Paired episodes](v36i_results.csv)

### V37 — Backspace Figadore

Keep v36k as the release. Candidate v37d scored 72 / 72 at two minutes and 450 / 450 at ten minutes. All three ten-minute attempts on each seed produced the same peak and final score with zero action errors. Speeds were 0.899 / 0.900, 0.880 / 0.887 and 0.887 / 0.899. All missed the 0.95 cutoff. The control also failed, so there is no accepted gain. The table shows the last attempt per folder.

Despite the platformer brief, the player pilots a ship. A hit turns a red invader grey and earns one point. Nearby ships can become infected again, so 39 initial red ships across five waves do not imply a score ceiling. Both long traces reached wave five and kept scoring, with no confirmed victory. The game uses a fixed internal randomizer, so matching A and B scores provide limited evidence about different trajectories.

The original v37 detector mistook gold score digits for distant enemies. v37b masked that area and tightened the red filter. v37c stopped on the rotating title model. Its 1.0× playback and zero score illustrate why we check the actual actions. v37d requires a live infection gauge before accepting the two-line gold end screen. The victory branch still needs a live win to test. On the final export, each seed logged one launch, 2,691 aiming decisions and 301 scans. No second launch occurred.

The route uses the description and controls and preserves the v36k fallback. It assumes 1600 × 1000 and estimates range using the settled camera pitch. This is less precise during level transitions. Retest the exact notebook on faster rendering hardware before promotion. No normalized reference is available.

[Diagnostic rows](v37_diagnostics.csv)

### Far From Ground Control

The exported v38 agent survived the full ten minutes in one life on both seeds. It reached 7,194 points on each, within six points of the 7,200 available before startup time. Playback was 0.997× on A and 0.955× on the B retry. The original B attempt scored the same at 0.935× and is excluded. All three attempts logged zero action errors. Keep v38 as the specialist for this game. The comparison with v36k remains provisional because no control pair passed the playback cutoff on both seeds.

A life earns about 12 points per game second. Each restart clears the live counter. The best reading therefore tracks the longest survival streak. This game has no calibrated reference in the DEV suite. The [episode ledger](v38_results.csv) records raw readings, including trials below 0.95× for troubleshooting.

The pilot estimates the positions of the red probe and dark meteors on a flat surface, accounting for perspective. It matches each rock to a nearby detection in the last observation and predicts separation along nine possible routes. That forecast includes the pending command and the drift after key release. The target near the center leaves room to dodge attacks from several directions.

The two-minute traces contain one start each, with no replay. A steered 30 times and coasted 567 times. B steered 65 times and coasted 532 times. Both reached the same peak of 1,433 with different actions. In the qualifying ten-minute traces, A steered 256 times and coasted 2,741 times. The B retry steered 233 times and coasted 2,764 times. Each started once and had zero replays or observed score drops.

The first two control pairs used different rendering settings and fell below the speed cutoff. The two matched control attempts use the specialist’s Chromium presentation flags. The first control used NVIDIA graphics and the initial retry used Intel graphics. The episode ledger lists the renderer for each trial. The evidence establishes the specialist’s survival time. It cannot isolate why the control ran slowly. All trials ran seed A before B, one at a time.

| Run | Minutes | Best points A / B | Final points A / B | Speed A / B | Qualified seeds |
|---|---:|---:|---:|---:|---|
| v38_control_2m | 2 | 812 / 564 | 368 / 325 | 0.822 / 0.815 | None |
| v38_control_retry_2m | 2 | 606 / 682 | 1 / 308 | 0.834 / 0.79 | None |
| v38_probe_2m | 2 | 1433 / 1433 | 1433 / 1433 | 0.998 / 0.997 | A, B |
| v38_matched_2m | 2 | 652 / 493 | 538 / 221 | 0.52 / 0.547 | None |
| v38_probe_10m | 10 | 7194 / 7194 | 7194 / 7194 | 0.997 / 0.935 | A |
| v38_probe_retry_10m | 10 | — / 7194 | — / 7194 | — / 0.955 | B |
| v38_matched_retry_2m | 2 | 667 / 702 | 58 / 478 | 0.562 / 0.525 | None |

## DEV inventory

| Game | v6 raw A / B | v10b raw A / B | v10b validation | Keep or test next |
|---|---|---|---|---|
| Asteroid Capitalist | 360 / 420 | 360 / 420 | scored / scored | Keep v17f. See the patrol and late payout notes above. |
| Backout | – / – | – / – | no reading / no reading | Corrected reader. V33 reached 4,158 / 6,142 in ten minutes. |
| Backspace Figadore | 9 / 9 | 9 / 9 | slow / slow | Aim missiles at red hulls. v37d reached 450 / 450 at ten minutes below the speed cutoff. |
| Blarglike | 3 / 3 | 3 / 3 | scored / scored | Release after each tile. Track failed moves to avoid spending battery on walls. |
| Boing Kat | 178 / 178 | 178 / 178 | scored / scored | Time Space from the distance to the next edge and the automatic forward speed. |
| Bridge The Gap | 0 / 2 | 26 / 45 | scored / scored | Keep v10b. Aim for the marker from the facing edge and measure growth during the hold. |
| Captain Katamov | 100 / 1300 | 100 / 1100 | slow / slow | Use v36k. All five maps cleared, 13,000 / 13,000 at ten minutes. |
| Cavebots | – / – | – / – | no reading / no reading | V34c Core still visible at 599.6 s on both seeds. Visual check only. |
| Dodge That Shit | 5.7 / 5.6 | 5.6 / 5.6 | slow / slow | V35d survived 64.0 / 99.3 seconds. Prior control too slow. |
| Domination | 0 / 0 | 0 / 0 | raw only / raw only | Use v24b for cooperative P1 coverage. Use v24 for balanced play. |
| Falling Down | 7 / 8 | 7 / 8 | scored / scored | Click to launch, steer every frame and keep the crossing target through scroll. See v15e above. |
| Far From Ground Control | 606 / 697 | 662 / 1306 | slow / slow | v38 survived ten minutes on both seeds at 7,194 points each. Predict drift and choose among nine routes. |
| Fat Kids Trampoline | 0 / 1 | 0 / 1 | scored / scored | Use both key sets. Avoid falls and keep each player on a separate half. |
| Gauntlet 13C | 10 / 10 | 10 / 10 | scored / scored | Test climbing first and measure whether collecting a nearby power-up justifies the detour. |
| Gravity Golf | 1 / 0 | 1 / 0 | raw only / raw only | Keep v13f. Check intermediate frames for motion and use sideways strokes on small rims. |
| Hyperspace | 9 / 6 | 9 / 6 | raw only / raw only | Keep v23. Predict red encounters and switch only when the other orbit is safer. |
| Jam Off Line | 315 / 399 | 315 / 399 | scored / scored | See v16 above for the centred board and arrow steering. |
| Junojs | 1895 / 1895 | 1895 / 1895 | scored / scored | Wait for the countdown and steer by angle around the centre, not pointer distance. |
| Lazer Car | 300 / 353 | 300 / 353 | scored / scored | Estimate time to the next laser and send one direction change per crossing. |
| Lost Parents | 1 / 4 | 4 / 4 | raw only / raw only | Keep v28b. Flat view and water-aware clothing matching reached 47 / 45 at ten minutes. |
| Lovely Drive | 19 / 21 | 19 / 21 | scored / scored | Keep v19f. Use the nearby stripe and paired steering controls. |
| Nine Lives | 0 / 0 | 0 / 0 | raw only / raw only | Use v26. Track eyes and cheese and project enemy motion. |
| Off Line | 36 / 28 | 36 / 28 | scored / scored | See v14b above for the tested dodge and healing strategy. |
| Petty Kingdoms | 10 / 6 | 10 / 6 | scored / scored | Preserve the initial player configuration. Compare territory after starting and after recruitment. |
| Protect The Base | 0 / 0 | 0 / 0 | raw only / raw only | Keep v29. Push back the first attacker, then guard the lane for 294 / 294 gold at ten minutes. |
| Radius Raid | 120 / 145 | 120 / 145 | scored / scored | Separate evasive movement from pointer aim. Compare sustained fire with short bursts. |
| Rainbow Right There | 31 / 31 | 31 / 31 | raw only / raw only | Use v25e inside v25f. Read filled pennants before buying income upgrades. |
| Ranger Down | 0 / 0 | 0 / 0 | scored / scored | Keep v20d. Verify tile shifts and seek edges with unseen neighbours. |
| Reverse Ground Battle | 1000 / 1100 | 1000 / 1100 | scored / scored | Detect enemy colour and test switching ground before crossing its path. |
| Roads | 898 / 916 | 898 / 916 | scored / scored | Keep v11. Detect the yellow button and move the road only when a red obstacle blocks the current height. |
| Rogue Reversal | 29 / 29 | 29 / 29 | slow / slow | V32 walked 5,996 steps on each seed. The proxy was already capped. Quests remain unfinished. |
| Shapeblocks | 0 / 0 | 0 / 0 | raw only / raw only | Keep v22h. Match cell masks and allow three frames per drag. |
| Sopwith Back | 200 / 0 | 200 / 0 | scored / slow | V39b reached 2,900 points on each seed at ten minutes. See the Sopwith Back follow-up below. |
| Space Invaders Reimagined | 1 / 1 | 1 / 1 | raw only / raw only | V30 tied v29 at the ten-minute limit of wave 5 on both seeds using two actions. |
| Star Crasher | 0 / 0 | 0 / 0 | slow / slow | V40 repaired and deployed the solar panel. The ten-minute candidate runs peaked and finished at 255 / 255 with qualifying playback. See the Star Crasher follow-up. |
| Stay Off The Line | 667 / 395 | 253 / 360 | scored / scored | Keep v18b. Release before tapping and avoid heads and trails. |
| Super Bunny | 0 / 0 | 0 / 0 | raw only / raw only | Use v27. Measure the moving green shelf before jumping. |
| Super Section | 1652 / 2302 | 1652 / 2302 | scored / scored | Wait for the Space prompt. Keep Space available for restarts and test shield purchases separately. |
| Terraform | 78 / 67 | 80 / 32 | scored / scored | Wait through the intro. Match the next falling element to a tile using the shortest rotation. |
| Theos Escape | 0 / 0 | 0 / 0 | raw only / raw only | Historical zeros used a faulty reader. Corrected v30 reached 1 / 1, v31b 10 / 10 in ten minutes. |
| Tir | 1 / 1 | 1 / 1 | scored / scored | Keep v21d. Resume thrust after each scan and stop when the sky clears. |

### Backspace Figadore follow-up

Both two-minute trials used the notebook exports, seed A then B. Each pair ran twice. The table records the retries. The first speeds were 0.889 / 0.889 for v37e and 0.895 / 0.897 for v37f. Each retry reproduced the first scores with zero action errors. Neither cleared 0.95× or matched v37d's provisional 72 / 72. Both remain diagnostic and were dropped before ten minutes.

| Trial | Points A / B | Retry speed A / B |
|---|---:|---:|
| v37e_pursuit | 64 / 64 | 0.888 / 0.886 |
| v37f_track | 51 / 51 | 0.897 / 0.895 |

In v37e the ship accelerates toward distant targets once aligned, accounts for extra travel and scans in three-frame turns. In v37f it ranks ships by their predicted bearing after the pending turn, rejects more uncertain motion estimates and limits turns to three frames while continuing the previous search direction. Each test changed several things together, so the scores cannot isolate any single change.

A separate 15-second v37d diagnostic captured six Chromium FpsRateLimited events on compositor updates and 42 rate-limited refresh attempts. The first gap between capture requests was about 309 ms, compared with 50 ms per simulated frame. The other five gaps followed the same pattern. Switching Chromium modes did not eliminate the stalls. The trace identifies a capture delay but does not establish its underlying cause. The evaluator and cutoff are unchanged.

The v37d A/B recordings show the longest interval between sampled score gains at 11.2–19.2 game seconds. The Level 2 banner is visible at 11.2 seconds with score 3, and the score reaches 4 at 19.2. Both recordings keep gaining points during the final minute. Each trace contains 1,534 decisions requesting a full left or right turn. V41 keeps v37d's aiming rule and extends a full turn by one decision interval. It skips sending a new command only when the queued keys already cover the requested interval. An offline input replay replaced 620 of 2,992 sequences per seed and reproduced the recorded key states. A delayed reply can extend the previous turn by four frames. The matched hardware screen is recorded below.

### Sopwith Back follow-up

Keep v39b. The two-minute screen gave v39b 1,000 / 700 peak points against 200 / 0 for the matched control. V39 scored zero on both seeds. The ten-minute confirmation gave v39b 2,900 / 2,900 against 400 / 700. Both v39b episodes ended at 2,500, ran at 0.986× and recorded zero action errors. The first control attempt ran below the cutoff on A and was excluded. The ledger records peak, final and calibrated scores alongside playback and duration. [Episode ledger](v39_results.csv)

### Star Crasher follow-up

V40 clicked the splash screen at 0.2 game seconds, began solar repair at 3.2, stopped repair at 16.2 and deployed the panel at 17.2 on each seed. The energy + fuel + parts reader reached 255 at 69.2 on both runs and stayed there through 120 seconds. Playback was 0.753× / 0.773×. The v39b controls recorded zero and hit their time limits at 43.75 / 36.65 game seconds. A ten-minute trial and a hardware screen on seed A were interrupted when another game was running. The fresh Intel UHD screen reached 255 at 0.998× on A. Both ten-minute v40 runs held 255 through the end of 600 game seconds with zero action errors (0.971× / 0.986×). This confirms raw candidate performance on A and B. A qualified matched control is still missing. [Episode ledger](v40_results.csv)


### V41 · Backspace Figadore matched input test

On Intel UHD, v37d and v41 both scored 60 on each seed and completed 120 game seconds with zero action errors. In each v41 episode the number of input sequences fell from 592 to 446, and all 599 decisions retained the control’s event and steering metadata. Playback changed from 0.835× to 0.698× on A and from 0.703× to 0.773× on B. Neither pair cleared 0.95×. V41 did not advance to ten minutes. [Episode ledger](v41_results.csv)
