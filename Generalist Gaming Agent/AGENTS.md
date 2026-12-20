# Generalist Gaming Agent team workflow

Use the user's standing delegation instructions for this competition.

- Work on one DEV game at a time. Run one episode at a time, seed A then B, and test candidate versions sequentially in separate run folders.
- Agents may research, inspect traces, review code and prepare notes for the current game while a test runs. Monitor memory, playback speed and action errors. Retry invalid episodes and exclude them from accepted comparisons.
- The game owner investigates traces, implements and tests the policy, and records what worked. Confirm both seeds at ten minutes and finish the review before starting the next game. Preserve the other specialist routes.
- Keep the Gemini assignments and holdout out of local development unless the user changes the split.
- Assign a separate reviewer to verify code, exported notebook, results, traces and notes. Resolve findings before publication.
- Assign GitHub staging, commit, push and remote verification to a separate publishing agent. Limit staging to reviewed paths. Keep competition data and private run files out of Git. When offline, commit locally and wait for connectivity to push.
- The coordinator owns integration, sequencing, status updates and final verification. GitHub publication does not grant permission to submit to Kaggle.
