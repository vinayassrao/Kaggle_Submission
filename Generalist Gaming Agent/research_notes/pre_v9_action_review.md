# Before v9 — what the agent saw and what it did

16 December 2026. Research on existing DEV episodes only. No candidate, holdout evaluation or submission.

## Decision

Use v6 as the control. First test a small change to control parsing. Then evaluate a separate vision experiment with candidate selection and action verification. Keep model size fixed for the comparison. The [v8a results](../v8a_dev_2m.csv) and [v8b results](../v8b_dev_2m.csv) show why. Across 20 matched games, v6 averaged 0.4346, v8a 0.4309 and v8b 0.4210. Both paired intervals include zero. The highlighted failures were chosen after seeing the results.

## Trace audit

Read steps.jsonl from both seeds in gga_eval/runs/v8b_dev_2m and count only entries with meta.vision.status equal to applied. The coordinates below are actual 1600 by 1000 pixels, for diagnosis only. Use no game names or fixed locations in the policy.

| DEV game | Observed intervention | What to test |
|---|---|---|
| Super Section | All 20 accepted plans label the key space but specify click. All 20 became centre clicks. The brief says no mouse input. The v8a parser reserves Space for restart, while the inherited mouse detector matches the word mouse even when negated. Neither agent sent Space. | Separate start, play and recovery roles. Keep a key available in each permitted state. Explicitly exclude negated input modes. Reject contradictory actions. |
| Terraform | 31 of 33 model clicks landed at x 792–800 and y 765–770 on the Restart link. The first suggestion in each seed was near Medium. Neither v6 nor v8a clicked in the restart region. The game restart handler cancels play and resets progress. Both v8b scores were zero. | Require explicit game-over evidence before an advisor can restart. Wait for an intro or transition to finish. Verify the target label at the proposed location. |
| Petty Kingdoms | Two Start clicks and 22 proposals labelled Recruit, 19 at (1152,400) and three at (1152,390). At 30.2 seconds on seed A the board showed Army 10/10, Recruit 0 and a slider. The model called the active board a menu. | Check prerequisites and visible changes after an action. Avoid repeating an unavailable action. Try another target or return control to the CPU. |
| Roads | Six of six accepted suggestions on seed B were Play Again at nearly the same location. The raw score rose from v6's 916 to 1190. | A retry after a new attempt can be appropriate. Reset repetition history on a real state transition. |

A logged click proves an input was issued. It does not prove the game accepted every click. Screenshots were sampled every five seconds. In Terraform the three difficulty buttons were visible again at 10.2 seconds on both seeds after a model click near Restart at 8 seconds. The combination is consistent with interrupted starts. Action overrides and timing were not independently randomized.

## Local model probe

Used the installed qwen3-vl:2b sequentially with six distinct saved seed A frames, no control brief, a thumbnail up to 896 by 560, temperature zero and 125 output tokens. Prompt used for the probe

> Transcribe only what you can see. List the visible interactive button labels, key instructions, and any quantity shown beside each control. Do not suggest any action or give coordinates. When unsure say unknown.

At frame 000604 the model read the Space start instruction, the three difficulty labels and Restart, and the full army and zero recruitment quantity. In Petty Kingdoms it also read 23 gold where the screen showed 13 and repeated the digit 5. At frame 000104 it read the Terraform intro and Restart. At frame 000004 it identified Start game in Petty Kingdoms and New Game and the drag instruction in Roads. This is a targeted diagnostic, not a measured accuracy gain. The first two frames were queried again to capture their console output. Ollama was unloaded afterward.

## Evidence from other work

- [Flexonafft's notebook](https://www.kaggle.com/code/flexonafft/qwen-you-have-10-minutes-gga) tracks commands with no visible effect per screen and detects alternating loops. [Lopure's notebook](https://www.kaggle.com/code/lopure/generalist-gaming-agent-variance-0-332-0-409) shares the ineffective-command warning. Reviewed their source without executing it. Shared code limits independent evidence.
- [Kaggle participant experiments](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295) reported regressions from automatic restart decisions. [Reward discussion](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/763537) illustrates how automatic animation can mislead feedback.
- [Set-of-Mark](https://arxiv.org/abs/2310.11441) motivates numbering detected regions for selection. [GameWorld](https://arxiv.org/abs/2604.07429) distinguishes semantic actions from raw control. Neither validates this setup on Qwen 2B. [VideoGameBench](https://arxiv.org/abs/2505.18134) highlights latency. Retain asynchronous execution.

## Proposed experiments

1. Test brief parsing alone on v6. Use synthetic cases for dual-purpose Space, explicit no-mouse instructions, P to pause, Escape to reset, player numbers and durations. Ensure negative instructions never introduce controls. Check both seeds on Super Section, Terraform, Petty Kingdoms, Roads, Bridge the Gap, Fat Kids Trampoline and Lovely Drive.
2. Before another long live run, label saved DEV screenshots with allowable actions and compare direct coordinate generation against selecting a numbered candidate or abstaining. Measure invalid control choices, wrong restarts, missed starts, latency and abstentions. Do not use the six probe images as an independent test.
3. Only after checking the CPU version, add a constrained advisor. Log the displaced CPU action, candidate, model choice, rejection reason and post-action evidence. Keep the CPU acting if advice is invalid or stale. Avoid crediting a CPU action that was replaced.
4. Compare each change against matched seeds on full DEV. Use the existing confidence gate before promotion. Any ten-minute diagnostic should include the three regression games, including Super Section and Terraform which were absent from the original seven. Those two need fresh ten-minute v6 baselines. Preserve holdout.
