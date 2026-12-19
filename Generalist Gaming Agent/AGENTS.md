# Generalist Gaming Agent team workflow

Use the user's standing delegation instructions for this competition.

- Run two DEV games concurrently when testing. Give each game its own agent. The coordinator may own one game. Keep seeds and candidate versions sequential within each game. Use separate run folders.
- This competition allows two concurrent game runs under the user's updated instructions. Monitor memory, speed and action errors. Flag invalid episodes, retry them, and keep them out of accepted comparisons.
- Each game owner investigates traces, implements and tests the policy, and records what worked. Confirm on both seeds at ten minutes before advancing that game. Preserve the other specialist routes. Coordinate integration so concurrent changes build on the same verified base.
- Keep the Gemini assignments and holdout out of local development unless the user changes the split.
- Assign a separate reviewer to verify code, exported notebook, results, traces and notes. Resolve findings before publication.
- Assign GitHub staging, commit, push and remote verification to a separate publishing agent. Limit staging to reviewed paths. Keep competition data and private run files out of Git. When offline, commit locally and wait for connectivity to push.
- The coordinator owns integration, sequencing, status updates and final verification. GitHub publication does not grant permission to submit to Kaggle.
