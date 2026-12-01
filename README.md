# Kaggle Submissions

My Kaggle competition work. Each folder is named after the competition and has its own README.

| Competition | Result | Folder |
|---|---|---|
| [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) | **0.80143** public | [Titanic - Machine Learning from Disaster](Titanic%20-%20Machine%20Learning%20from%20Disaster/) |
| [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) | **#161 / 3,768** (top 4.3%), private **0.94948** (late, unranked: **0.94962**, provenance-clean stack) | [Predicting Credit Card Fraud](Predicting%20Credit%20Card%20Fraud/) |
| [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent) | **0.062** public (v1 baseline, ongoing) | [Generalist Gaming Agent](Generalist%20Gaming%20Agent/) |

**Lessons:** [PLAYGROUND_PLAYBOOK.md](PLAYGROUND_PLAYBOOK.md) holds the rules learned from finished competitions (validation, stacking, public-leaderboard traps, final selection). Each finished competition also has a `POSTMORTEM.md`.

**Predicting Credit Card Fraud, after the close:** late-submission experiments E1-E5 tested each post-mortem lesson (see its README, "Late submissions"). The biggest: dropping stack members that were early-stopped on their scored fold lowered CV but raised private to 0.94962. Parked for later: E6 (self-supervised transformer pretrained on train + test).

Competition data is not committed (Kaggle rules). Download it from each competition's **Data** tab into that folder's `data/` directory.
