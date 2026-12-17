# V10 research — learn a control skill during play

17 December 2026, IST. Research only. No agent edits, new game runs, Kaggle submissions or holdout access. Public notebook sources were inspected as text through the Kaggle CLI, never executed. Notebook links can change when authors publish new versions.

## Recommendation

Start from v6 and test a small library of feedback controllers. One controller owns the inputs for a short attempt, measures what happened, and either adjusts one parameter, releases control or falls back. Keep the fast path on CPU. Only add a model after demonstrating that reading the brief and tracking pixels cannot select the skill reliably. V8b and v9b already tested model advice on individual moves and menus. This experiment changes what the agent learns and controls within a game.

## Evidence from our runs

- V6 remains the strongest submitted agent at 0.071. V7's 0.059 followed a short-run DEV gain and a longer-run loss. V8b and v9a trailed v6 on their respective matched sets. [V9b](../v9b_screen_2m.csv) applied seven suggestions in 14 episodes. Its only game-level win had no model intervention. Earlier entry into Petty Kingdoms did not improve territory. Menu success is an intermediate observation.
- The local harness in data/generalist-gaming-agent/gga/lockstep.py uses 20 simulation frames per second and a decision grid of four frames. The sequence tool in protocol.py accepts timed steps in frames. One decision can schedule multiple steps. A new command can replace a program. A skip lets it run. This describes the local package only.

### V6 ten-minute input audit

From gga_eval/runs/v6_screen_10m/{a,b}/GAME/steps.jsonl. Count accepted sequence commands by number of steps and count distinct held-pointer positions in single-step button sequences. Peaks are running best raw readings at 120 and 600 seconds within the same run.

| Game and seed | Peak at 120 s | Peak at 600 s | Single-step sequences | Multi-step sequences | Distinct hold points |
|---|---:|---:|---:|---:|---:|
| Bridge the Gap A | 2 | 3 | 126 | 88 | 9 |
| Bridge the Gap B | 2 | 3 | 138 | 80 | 9 |
| Roads A | 898 | 915 | 499 | 0 | 9 |
| Roads B | 916 | 1656 | 378 | 0 | 9 |
| Radius Raid A | 115 | 270 | 403 | 35 | 9 |
| Radius Raid B | 145 | 280 | 330 | 37 | 9 |

All 168 multi-step Bridge the Gap inputs contained a key and a 120 ms mouse press from the generic recovery path. Roads issued no explicit drag tool calls. Consecutive held inputs can still move the pointer. Command count does not establish physical hold duration or a specific cause of death. The missing capability is a deliberate relationship between a measured target and an input path or release time. [Explorer source](../gga_eval/agents/external/cpu_explorer.py) credits global pixel change and novelty. It never estimates how long to hold for a target distance.

## Kaggle discussion review

- [December 17 evaluation question](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/769176) reported a local-to-public gap and asked about cadence, viewport and aggregation. No replies when checked. Do not infer a server mismatch or apply a conversion factor. [Local timing experiments](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762744) motivate recording actual effect frames.
- [December 16 licensing question](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/768887) also had no reply. Use original implementations and record sources.
- [Executable world models](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/768008) describes a participant's difficulty with state evaluation and simulation even when a visual recreation looked convincing. Prefer a small measurable relationship to full game reconstruction.
- [Controller supervision](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766900) reports saving earlier controllers, distinguishing current progress from best-score banners and allowing transient flashes to settle. Identical-code public results of 0.406 and 0.371 are participant reports.
- [Failed reflex experiments](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766295) reported losses from unsolicited overrides. [Fine-tuning discussion](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/766682) contained opinions and plans, no controlled improvement to justify training yet.

## Ten public notebooks inspected

Selected from the recent and score-sorted listings. Several share code. Public title scores are not independent comparisons of hidden-game skill.

| Notebook | What the source or experiment shows |
|---|---|
| [Layered multimodal behavior tree](https://www.kaggle.com/code/huangyingkun/gga-layered-multimodal-behavior-tree-v0-1) | Embedded modules define conditions, action timeouts, failure reasons, pending updates and a background planner. Borrow the separation between decisions and execution. No score claim needed. |
| [17 versions, no real gain](https://www.kaggle.com/code/goodpjw2008/gga-17-versions-no-real-gain-lb-0-409) | Recomputed 50 listed scores across 17 variants. Mean 0.3583, sample SD 0.01674, range 0.324–0.409. The variant reaching 0.409 averaged 0.364375 across 16 runs. The author reports permutation p=0.78. Only the descriptive statistics were recalculated. These are not our noise estimates. |
| [Universal V35](https://www.kaggle.com/code/evgendvorkin/gga-universal-54-58-77-47-6-game-local) | Phase35 distinguishes an issued input from visual confirmation. Trust35 checks motion predictions on uniquely identifiable objects. The reported 54.58% to 77.47% was six local games, one seed, two minutes. Two raw results regressed. |
| [Grid navigation candidate](https://www.kaggle.com/code/kozykappa/gga-grid-navigation-candidate) | The opening controller expires and can hand back control early on errors or inactivity. The provisional controller's extended window depends on the initial request still being pending. |
| [Qwen, You Have 10 Minutes](https://www.kaggle.com/code/flexonafft/qwen-you-have-10-minutes-gga) | Checks running input programs, compares frames and tests replacement controllers. Preserve a working action long enough to observe its consequence. |
| [CPU-only sample experiment](https://www.kaggle.com/code/dariushafshar/gga-cpu-only-0-196-public-lb-sample-games-alone) | The routing switch isolates public samples from the general fallback. The author attributes 0.196 to samples alone. Four of sixteen public games can contribute up to 0.25, while private games exclude those four. Do not subtract a fixed offset from other scores. |
| [Qwen actor and coach](https://www.kaggle.com/code/dennis6886/gga-agent-qwen-actor-and-background-coach) | The author describes waiting for repeated failures before keyboard recovery. The implementation shares much of the public controller stack. |
| [Hybrid deliberator](https://www.kaggle.com/code/alessandroflati/gga-qwen4-hybrid-deliberator) | RealHybridAgent configures a slower deliberator alongside an opening policy and reflex layer. The dispatch includes scripted sample solvers. |
| [Coach specialists](https://www.kaggle.com/code/ctogaurav/gga-v47-coach-specialists) | VisionRoute supports abandoning a specialist for a general fallback. The author reports 0.410 and 0.358 on two attempts. |
| [Variance and controller trials](https://www.kaggle.com/code/lopure/generalist-gaming-agent-variance-0-332-0-409) | Genre hints and a pair of past frames provide temporal context. Treat genre as a hint that must agree with observations. |

## Research basis and trade-offs

[Options](https://papersdb.cs.ualberta.ca/~papersdb/uploaded_files/470/paper_SPS-aij.pdf) describe actions with initiation, internal policy and termination. [OCAtari](https://arxiv.org/abs/2306.08649) illustrates the utility and difficulties of object representations. We would have to infer objects from screenshots alone. [Think Offline, Act in Real Time](https://arxiv.org/abs/2611.24590) reports 47.80% mean progress for program policies versus 30.90% for its trained controller across 170 GameWorld tasks with repeated attempts. That setup permits between-attempt revision. It does not demonstrate the same gain on Kaggle. [Voyager](https://arxiv.org/abs/2305.16291) motivates reusable skills and verification, though Minecraft has different observations and tools.

A fixed library with online parameter adjustment is cheaper to inspect and run on this laptop than generating arbitrary controller programs per game. It may cover few games. A general VLM planner remains worth testing later if routing or objective recognition is the limiting factor. Fine-tuning and whole-game simulation need separate evidence and resources.

## Proposed first experiment, no implementation yet

1. Choose one shared mechanic, hold until a measurable target and release. Trigger only from strong control-brief evidence plus a stable tracked relation. Do not branch on game IDs. Keep normal v6 unchanged when evidence is absent.
2. Run the detector in observation-only mode on DEV first. Record candidate regions, confidence, actual held buttons, effect frames and later screenshots. Five-second screenshots cannot resolve subsecond transitions. Capture short windows around probes. Use game readers for evaluation only.
3. Test v6 against a fixed-duration controller and then one that estimates response per frame from two different safe holds, predicts the release frame and corrects from visible overshoot or undershoot. Use small bounded adjustments. Do not assume a longer hold always helps. A controller can act only when it can distinguish an input-related change from background motion.
4. One controller owns the inputs until completion. Check the live program before replacing it. Issue an explicit release and revert to v6 on tracking loss, stale state, refused input, timeout or repeated failed predictions. Keep a known working parameter set within the episode. Clear it when the game changes. Avoid any score-reader input, game source or cross-game learned state.
5. First test Bridge the Gap and Gravity Golf as transfer probes, plus Roads, Lovely Drive, Fat Kids Trampoline, Super Section and Petty Kingdoms as controls. Gravity Golf lacks a calibrated score, so report it separately as a diagnostic. A single scorable target cannot establish generality. Add another scorable mechanic such as continuous steering only after timing works. Log missed starts, false interventions, effective durations, successful releases, latency and best raw score. Measure improvements against v6 on the same game builds and seeds, one browser at a time.
6. Keep two-minute screening and full DEV separate. Use matched games, report excluded pairs, and verify a promising candidate at ten minutes. Include an extra seed for targeted robustness before any leaderboard decision. Keep holdout untouched until the established gate passes. No public score projection.
