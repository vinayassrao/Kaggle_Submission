# V7 ten-minute regressions and vision model research

15 December 2026. Research only. No holdout games or new gameplay runs.

## Evidence

[Input counts](v7_10m_inputs.csv) cover all 23,988 decisions in the eight targeted episodes. [Paired outcomes](../v7_10m_comparison.csv) include all seven games. Each episode comes from `gga_eval/runs/{v6,v7}_screen_10m/{a,b}/<game>/steps.jsonl`. For each decision count the first sequence step or the direct key parameter once per category. Directional means WASD or any arrow key. Held positions count distinct coordinates in sequence steps with a mouse button down. Score samples are about one second apart. The ten-minute runs did not save images. The game source and local readers were used for offline diagnosis only.

Both versions sent valid actions with zero drops. Neither cooldowns nor explicit release sequences fired in either game. V7 changed how it ranks actions. It takes one delayed visual measurement and discounts recent background motion, while v6 credits successive changes and novelty. V7 can also miss a measurement if another action replaces it early. The traces lack internal reward values, so we cannot isolate those changes.

## Fat Kids Trampoline

The local reader takes the better player's points. The game binds P to pause, Escape to reset, and movement to resume. The inherited action generator mixes these controls. Across seeds, v7 issued 197 P commands vs 28 and 54 Escape commands vs 20. Directional commands fell from 1,449 to 825. Of 184 v7 sequences containing P, 156 were followed within two seconds by a press_key recovery attempt. The equivalent count was 13 of 26 for v6. Counts are commands, not confirmed transitions. The frozen-screen recovery loop plausibly interrupted play. No conclusion about exact time paused is possible. Test a generic control classifier that reserves pause and restart for confirmed states and also filters random recovery inputs.

## Roads

The road changes height under a held pointer. Both versions sample nine fixed hold positions. V7 made 465 and 434 held steps vs 371 and 313. More holds alone did not reliably improve distance. Seed A improved by 244 m, while seed B lost 753 m. V6 seed B reached 1,656 m at 341.2 seconds and held that reading for 183 samples. Its next-best observed attempt was 1,185 m, also above v7's 903 m best. Attempt peaks are approximated by the last sample before a distance drop plus the final reading. A missed reset can merge attempts. The timing of steering and hazards needs video or sampled screenshots to diagnose. Log pointer-down paths and screen changes around distance resets on subsequent DEV runs.

## Proposed test before adopting a vision model

[VideoGameBench](https://arxiv.org/abs/2505.18134) identifies latency as a real-time problem. [ZETA](https://arxiv.org/abs/2611.36517) separates fast control and slower reasoning. The [Kaggle actor and coach example](https://www.kaggle.com/code/kindasomethin/gga-0-415-thinking-coach-fast-actor-turn-mode) discards old plans. [Participant restart experiments](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295) warn of false restarts. These are design leads, not evidence of gains for this agent.

1. Compare unchanged v6 with a brief-only classifier for gameplay, pause, reset and pointer controls. Keep all other settings fixed. Use the two problem games plus the five original checks, matched seeds, sequentially.
2. Evaluate [Qwen3-VL-2B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) on saved DEV screens before live use. The Q4_K_M weights and F16 visual projector total about 1.93 GB on disk. Measure peak memory, latency, false restart suggestions and correct control classifications on the 6 GB RTX 3050. Actual memory use includes runtime buffers. No model has been downloaded or timed.
3. If useful, ask a background worker for screen state, controls and visible targets on startup or sustained stalls. Allow one request at a time, validate its structured output, discard stale replies after scene changes and continue v6 when unavailable. Keep rapid pointer control local. Never expose game IDs, reader scores or game source to the agent.
4. Compare the brief-only and vision-assisted variants separately at ten minutes. Record action selection, reward, cooldowns, model age and screenshots around stalls. Use the full paired DEV gate before promotion.
