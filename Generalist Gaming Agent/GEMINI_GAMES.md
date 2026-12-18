# Gemini assignment • 10 Generalist Gaming Agent DEV games

Work on these games in order, starting with **boing_kat**. Finish one before starting another. Codex owns Jam Off Line and the remaining games locally. Keep all holdout games untouched. This is a private development notebook. Do not submit it or publish assets.

| Practice game ID | v6 A / B | Reference | First experiment |
|---|---|---|---|
| boing_kat | 178 / 178 | 356 | Measure forward speed and jump at the last safe edge. Compare against periodic Space. |
| blarglike | 3 / 3 | 902 | Send one arrow tap per tile. Track battery, visited cells and blocked moves. |
| gauntlet_13c | 10 / 10 | 20 | Compare climbing alone with taking a nearby pickup. Check whether attacks interrupt motion. |
| junojs | 1895 / 1895 | 4374 | Wait through the countdown. Measure orbital angle and direction before aiming. |
| lazer_car | 300 / 353 | 1106 | Estimate laser crossing time and reverse direction once per threat. |
| petty_kingdoms | 10 / 6 | 2 | Preserve the starting setup. Compare territory growth with and without recruitment. |
| radius_raid | 120 / 145 | 200 | Separate aiming and movement. Compare sustained firing with short bursts while dodging. |
| reverse_ground_battle | 1000 / 1100 | 2200 | Release Space at the title. Detect enemy colour and switch ground before contact. |
| super_section | 1652 / 2302 | 4604 | Wait for the Space prompt. Separate rotation from shield purchases and restart logic. |
| terraform | 78 / 67 | 126 | Wait through the intro. Match each falling element by rotating the shortest way. |

The scores above are historical two-minute raw peaks from Windows. Re-run the bundled v15e control on Kaggle for matched comparisons. Blarglike is a host sample. The other nine are community games. Compare raw scores within each game because the local proxy clips at one.

## Instructions for Gemini

1. Read the game brief and inspect a control run. Use only screenshots, supplied controls and permitted action feedback in the agent. The evaluator can read scores separately. No game IDs, game scripts, score readers, network calls or seed-specific paths in the policy.
2. Write one independent specialist per game with a narrow brief and visual check. Keep the v15e fallback. Name each result gem_<game>_v1 and increment the version for changes. Never edit the shared baseline.
3. Run both salts a then b, one job at a time. Test at two minutes. For a promising change compare both policies at ten minutes and repeat the winning candidate. Check raw score, speed, errors and trace quality. If one seed regresses investigate before accepting. Mark inconclusive runs honestly.
4. Return the candidate Python source, notebook, episodes.csv and concise game notes covering controls, evidence, failed attempts, limitations and dependencies. Include complete changed Python in implementation reports. Keep images and game data private. Do not change the shared evaluator, calibration, split or other routes.
5. Send each finished result back to the owner for integration. Start a new notebook copy for each game. Do not combine ten independent forks of Agent.

## Setup

Attach [competition data](https://www.kaggle.com/competitions/generalist-gaming-agent/data) and [Jam games](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set). A private Kaggle development session needs Chromium and Playwright. Use the optional installer only if a network-enabled practice session is available and permitted. Otherwise attach compatible offline dependencies. The scoring harness here is for development only. The final competition submission runs offline. No Kaggle credentials are needed in the code.
