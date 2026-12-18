# Gemini prompts for the ten-game assignment

Upload GEMINI_GAMES.md, Gemini_DEV_10.ipynb and Gemini_Handoff_v15e.md to Gemini. If the notebook format is unsupported, send the plain text copy of its cells to Gemini and keep the original .ipynb for Kaggle. The full history is optional if context is tight.

In a private Kaggle practice notebook attach [competition data](https://www.kaggle.com/competitions/generalist-gaming-agent/data) and [Jam games](https://www.kaggle.com/datasets/alexchilton/gga-open-jam-games-test-set). Keep your API token and local game files private. The bundled setup was checked locally. Kaggle browser setup remains unverified.

## 1. Start with Boing Kat

Read the assignment first, then the notebook and the project history. Your scope is the ten DEV games in GEMINI_GAMES.md. Codex owns Jam Off Line and all other games. Work on one game at a time, starting with boing_kat. Our goal is transferable skills for hidden games.

Use a private Kaggle copy of Gemini_DEV_10.ipynb. Check the two data attachments and Playwright Chromium setup. Run the unchanged v15e baseline for two minutes on seed a then b. Inspect frames and traces to learn the scoring mechanic and explain failures. For Boing Kat measure forward speed and distance to the edge, then compare a timed jump with periodic Space. Use only permitted observations and actions in the agent. No game IDs, score reader access, page scripts, seed-specific logic, model APIs or hidden state. Keep the evaluator separate. Preserve the baseline fallback for unrelated games.

Implement the solution inside PATCH, set READY only after implementation and return a complete private practice notebook. If you cannot execute on Kaggle, label it untested and tell me exactly which cells to run and which outputs to return. Never invent scores. Do not publish, submit, contact anyone or edit the shared repo.

## 2. Validate and deliver

Test the candidate for two minutes on a then b, one job at a time. For a promising change, run the baseline and candidate at ten minutes on both seeds, then repeat the winner. Compare matched episodes only. Require status ok, a valid reader, speed at least 0.95 and zero action errors. Report raw peaks even when scores clip. Investigate regressions. If a test fails, explain why and mark the result unresolved. Use a new version number for changed code.

Return the .ipynb, candidate.py, the isolated specialist patch, episodes.csv for each experiment and per-game notes. Include the complete changed code in the notes, how the route activates and resets, what failed, evidence by seed, dependencies and any remaining uncertainty. Keep screenshots private. Stop on this game until results are sound.

## 3. Continue after a confirmed result

Use a fresh copy of Gemini_DEV_10.ipynb and select the next unfinished game listed in GEMINI_GAMES.md. Use the unchanged v15e control. Do not stack previous specialists or overwrite earlier outputs. Repeat the same discovery, implementation, validation and delivery process. Stay within the assigned ten games. At the end return a summary table with each game's raw control and candidate scores, run duration, speed, action errors, and integration risks.
