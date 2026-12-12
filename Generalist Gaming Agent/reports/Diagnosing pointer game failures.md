# Diagnosing pointer game failures

Research and local checks, 12 December 2026

The two zero-score games in the v4 screen have different explanations. Petty Kingdoms has a working start button that the saved click coordinates missed. The local Rogue Reversal bundle requests a missing stylesheet, causing its movement control to collapse. These findings support different next steps for the agent and the benchmark.

## Petty Kingdoms

The author's instructions describe a turn-based strategy game: select a region you own before buying or sending troops. The local benchmark counts regions owned by player one. A first point can therefore mean that the game started and assigned a region, even before the player made a strategic decision. [Author's game page](https://js13kgames.com/games/petty-kingdoms) · [Local reader](../gga_eval/readers/jam.py)

I served the original local bundle over HTTP and measured its initial layout in headless Chromium at 1600 × 1000. Start game occupied approximately x=742–882 and y=403–447. Across both seeds, zero of v4's recorded clicks fell inside that rectangle. Clicking the button directly in the diagnostic produced one player-one region. In the older random-agent seed A trace, a click at (822, 413) preceded the first positive reading at 20.2 seconds. It lands inside the independently measured rectangle. V4 used 52 distinct recovery positions per seed, but its grid straddled the button. The published entry also identifies the original author and game build. [Game repository](https://github.com/js13kGames/petty-kingdoms) · [V4 measurements](../v4_screen_comparison.csv)

## Rogue Reversal

The published HTML asks the browser for `css/game.min.css`. The local jam bundle contains `css/game.css` instead. The published stylesheet specifies a 322 × 372 game panel and 64 × 64 action items. In a fresh local HTTP session the requested CSS returned 404. The game created its Forward element, but Chromium measured it as 0 × 0. The whole item strip had zero height. [Published HTML](https://raw.githubusercontent.com/js13kGames/rogue-reversal/master/index.html) · [Published stylesheet](https://raw.githubusercontent.com/js13kGames/rogue-reversal/master/css/game.css)

In a second fresh browser page I fulfilled just that one missing response in memory with the bundled game.css. Forward became 64 × 64, and a direct click advanced the displayed score from 0 to 1. This isolates a rendering defect. It does not establish how v4 would perform in a full corrected episode. The original random agent recorded raw scores of 2 and 4, which are compatible with a partly playable page: the game also binds the room itself to use the equipped item. [Original game logic](https://github.com/js13kGames/rogue-reversal/blob/master/js/game.js) · [Playwright mouse coordinate convention](https://playwright.dev/docs/api/class-mouse)

## Next experiment

1. **Benchmark check.** Reproduce the Rogue Reversal stylesheet workaround inside the local evaluation harness, then rerun idle, random and explorer on the corrected build sequentially. Version the correction and any recalibration so results from different renderings remain identifiable.
2. **Agent check.** On Petty Kingdoms, test a screen-only button detector using higher-resolution crops around text or bordered controls. Use both existing seeds and keep Roads as the regression check. Record whether the predicted click hits the visible start control, time to first owned region and peak region count. A score above one gives stronger evidence of subsequent play. Use measured rectangles and evaluator state only to audit the experiment.
3. **Decision.** Expand to the full development suite only if a general visual policy reaches a target the prior agent missed and preserves the control result. Keep the existing Kaggle submission while the local benchmarks are being validated.

The diagnostic used ordinary Chromium pages served on localhost. The archived competition episodes used the lockstep harness, so browser measurements above are independent reproductions. No dataset files, recorded scores or submitted agents were modified.
