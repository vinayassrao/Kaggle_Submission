# Before v10b — what to learn during a game

18 December 2026 IST · Research only. Reviewed the Kaggle CLI discussion feed, competition pages, and recent, hot and score-sorted notebook listings. Read six public notebooks as text without executing them. Rechecked local DEV logs. No model changes, holdout access or submissions.

## Decision

Use v6 as the fallback. First test whether the agent can predict the effect of a timed input on a visible target. Then give a controller the ability to act on that prediction. Keep the planner out of the time-critical input loop. The broader research goal is to learn different skills from the brief and from failed attempts within a single game.

[Kaggle's evaluation](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation) averages 16 games on each leaderboard. The four samples can account for up to 0.25 on public and contribute nothing on private. Even perfect sample play would require about 0.451 on the other 12 public games to reach the observed 0.588 leader. That arithmetic says nothing about the leader's implementation. [The benchmark team](https://generalistgaming.org/) describes real-time play from pixels. Use the competition rules and harness for Kaggle-specific behavior.

## What changed on Kaggle

- [Evaluation thread](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/769176). One new reply cites 20 simulation frames per second and four frames between decisions, matching our local harness. The participant also asks for organizer confirmation. The thread does not establish a hosted timing mismatch. Use observed frame numbers, actual image dimensions and accepted input times.
- [Experiment reports](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295) describe variation on unchanged code and setbacks from interference. [Controller supervision](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766900) suggests retaining a working controller and checking for misleading score banners. These are participant accounts. [Local testing discussion](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/765426) reinforces reviewing gameplay when a local gain fails to transfer.
- [Updated 17-version study](https://www.kaggle.com/code/goodpjw2008/gga-17-versions-no-clear-gain-lb-0-414). The author now reports 51 runs averaging 0.359 with SD 0.018 and permutation p = 0.74. I recalculated the B2 row from its 17 listed scores. Mean 0.3673, minimum 0.337, maximum 0.414. The maximum exceeds its own mean by 0.0467. The study does not measure our variance.
- [Özer's controller](https://www.kaggle.com/code/ozertuu/gga-agent-0-429) tries a proposed controller against recent images and checks output parsing. This catches malformed actions. Replayed frames cannot show where an untried action would have led. [Jain's actor and coach](https://www.kaggle.com/code/kindasomethin/gga-0-415-thinking-coach-fast-actor-turn-mode) lets a controller act between slower decisions and supplies failure context. [Lopure's variant](https://www.kaggle.com/code/lopure/generalist-gaming-agent-variance-0-332-0-409) shares the controller trial. These are related implementations.
- [Shaikh's hybrid](https://www.kaggle.com/code/sameershaikh27/gga-first-agent-qwen-and-pixel-solvers) keeps CPU behavior available while a model starts. [Flati's two-tier implementation](https://www.kaggle.com/code/alessandroflati/gga-qwen4-two-tier-agent) checks whether the view stayed unchanged after an action before warning its planner. For games with animated backgrounds, test for a change around the target instead of hashing the entire screen. No evidence here identifies the first-place method.

## How other teams approached the problem

| Source | What they did | What transfers and what requires testing |
|---|---|---|
| [AutoPILOT research and recorded controllers](https://autopilot-harness.github.io/) | On the subset of games where waiting hurts, removing controllers cut success from 62.5% to 50.8%. In turn-based games removing action sequences cut success from 83.3% to 78.3%. | Choose the type of control by how quickly the game changes. The study used a different model, task metric and environment. |
| [Think Offline, Act in Real Time](https://arxiv.org/abs/2611.24590) | Over 170 tasks, programs revised between attempts achieved 47.8% mean progress versus 30.9% for a trained controller. | Store an improved timing rule across retries. Eight separate attempts in this study differ from one continuous Kaggle episode. |
| [Stick Hero engineering walkthrough](https://gameautomators.com/book/Examples/stick_hero.html) | Detect the pillars and convert distance to press time with a linear equation. | Measure the landing interval on Bridge the Gap. Estimate growth speed from observations. Hard-coded color and timing assumptions may fail elsewhere. |
| [Hackerchai's WeChat Jump Jump blog, Chinese](https://blog.hackerchai.com/posts/python-weixin-jumpjump-principle-analysis/) | Wait until the piece settles, locate its base and the next platform center, then calculate press time from their separation. | Check that a new attempt is ready. Derive dimensions from the image and calibrate locally. Gravity Golf needs direction and trajectory checks before assuming any distance rule. |
| [Roboflow's Dino bot](https://blog.roboflow.com/ai-powered-chrome-dino-bot/) | Detect obstacles, then decide when to jump or duck by position. | Separate detection from actuation. Hand-labeled game-specific training and fixed thresholds limit transfer. Test time to contact from successive detections. |
| [Aura's playtesting blog](https://www.tryaura.dev/updates/autopilot-continually-learning-real-time-general-playtesting-system/) | Uses fast routines for events that a slower decision model would miss. | The system can read internal game state. Our agent must infer state from permitted observations. |
| [DeepMind's SIMA 2](https://deepmind.google/blog/sima-2-an-agent-that-plays-reasons-and-learns-with-you-in-virtual-3d-worlds/) | Combines language-labeled demonstrations and experience on new tasks. | A longer-term training direction. It supplies no evidence that a small local model can reliably drive every frame. |

## Evidence from our ten-minute traces

I joined logged decisions by simulation frame within each game and seed and compared the requested tool and parameters. Times are seconds of game time. Missing frames are skipped. The first difference is descriptive. The game states need not have been identical.

| Game | First different command A / B | First bonus A / B | Mean score change |
|---|---:|---:|---:|
| Bridge the Gap | 4.0 / 13.6 | 302.6 / 213.6 | −0.1250 |
| Fat Kids Trampoline | 27.6 / 23.4 | 81.0 / 183.0 | −0.5000 |
| Roads | 227.2 / 279.0 | 172.4 / 275.4 | −0.1204 |

Source runs were v6_screen_10m and v10a_dev_10m under gga_eval/runs. Compare [ten-minute results](../v10a_screen_10m.csv) and [two-minute measurements](../v10a_control_audit.csv). A bonus cannot explain the first divergence in the first two games. On Roads it preceded divergence, which still leaves timing, game variation and later decisions as possible causes. The 96 × 60 tracker reduces a six-pixel marker to 0.36 pixels on our 1600-wide frames. That is a reason to test a native-resolution crop.

## Next experiment in order of value

1. Run a short matched comparison on Bridge the Gap, Fat Kids Trampoline and Roads, one episode at a time. Compare v6, v10a with measurement enabled and bonus disabled, and saved v10a. Keep seeds, asset revisions and initial conditions matched. Repeat any unstable baseline before interpreting small differences. Separate the cost of tracking from the effect of rewarding motion.
2. In observation mode, locate the playable area, track a target at native resolution and record every available decision around a hold and release. Measure missed detections, actual effect frame, predicted endpoint error relative to target width and recovery time. The saved five-second images cannot resolve a 200 ms decision. Test the predictions on later attempts before letting them steer.
3. Compare fixed and adaptive durations. For a growing object, estimate pixels per effective frame from two different holds. Aim inside the landing interval, schedule the hold and explicit release together and observe the outcome. Reject poor fits, stale frames and ambiguous targets. Give only one controller ownership of input. Return to v6 on failure. Use only screen and brief for play, with readers reserved for offline evaluation.
4. Test transfer to a second scorable skill such as continuous steering on Roads. Gravity Golf is a diagnostic until calibrated. Use the original seven and both seeds before full DEV. Require a positive paired result beyond measured noise and confirmation at ten minutes before promotion. Protect the holdout.
5. If routing remains the obstacle, test a slower planner that chooses among validated controllers and sets parameters from a few images. Compare against the same library with simple routing. Do not allow a late reply to interrupt an active gesture. A stronger planner has value only if it selects better skills or recovers faster.
