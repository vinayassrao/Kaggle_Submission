# Running v25 (GPT-2 generative classifier) on Kaggle's 2× T4 GPUs

> **Update, 1 Dec 2026:** final result #161 of 3,768 (private 0.94948). Late experiments E1-E5 and the best file of the project (`e2_clean_cbag`, private 0.94962): see [README.md](README.md) "Late submissions" and [POSTMORTEM.md](POSTMORTEM.md) section 5. Parked for later: E6 (self-supervised transformer).

The script is `kaggle_v25_gpt2.py` in this folder. It's self-contained and runs unchanged locally or on Kaggle.

1. **Create the notebook:** on kaggle.com, open the competition https://www.kaggle.com/competitions/playground-series-s6e11 → **Code** → **New Notebook**.
2. **Settings (right-hand panel):** Accelerator → **GPU T4 x2**. **Internet → On** (needed to download GPT-2 the first time). Under **Input**, the competition data is already attached at `/kaggle/input/playground-series-s6e11`.
3. **Add the script:** upload `kaggle_v25_gpt2.py` (Input → Upload → New dataset), or paste its contents into a cell that starts with `%%writefile kaggle_v25_gpt2.py`.
4. **Run, in one cell each:**
   - `!python kaggle_v25_gpt2.py bench --steps 200` (a quick speed check: prints vocabulary size, GPU memory and the time per fold)
   - `!python kaggle_v25_gpt2.py kaggle --epochs 4 --orders 8` (trains folds 0, 2, 4 on GPU 0 and folds 1, 3 on GPU 1 at the same time; each finished fold is saved to `/kaggle/working`, and a rerun skips folds that are already done)
   - `!python kaggle_v25_gpt2.py collect` (builds `v25_gpt2_oof.npy` and `v25_gpt2_test.npy`, and prints the CV AUC)
   Tip: use **Save Version → Save & Run All (commit)** so it keeps running in the background for up to 12 hours.
5. **Bring the results back:** from the notebook's **Output** tab, download `v25_gpt2_oof.npy` and `v25_gpt2_test.npy` (and the `v25_f*_*.npy` parts) into `e:\Kaggle\Predicting Credit Card Fraud\oof\`. Then run the stack gate (`v31_stack.py`).

---

## Mandatory 5-Pass Pre-Flight Check Before Any Kaggle / Long GPU Run

Always verify **all 5 checks** (do not skip any) before committing a long GPU run:

1. **Check 1 — Exact Mode, Flags & Syntax:** Double-check the CLI subcommand/mode (`bench`, `folds`, `kaggle`, `collect`), `--folds`, `--batch`, `--epochs`, `--orders`, and run `python -m py_compile` locally before uploading.
2. **Check 2 — Accelerator Dtype & Memory Margin:** Confirm GPU architecture compatibility (`torch.float16` + `GradScaler(enabled=(AMP==torch.float16))` on Kaggle `T4`; never `bfloat16` scaler) and run a short 100-step `bench` / Fold-0 smoke test to verify peak VRAM stays well under limit (`< 11–12 GB` on 14.5 GB T4, `< 4.8 GB` on local 6 GB RTX 3050).
3. **Check 3 — Full 12-Hour Time Budget (`Train + Val + Test`):** Measure **both** training throughput and full validation + test inference time (`~155 min` for 4-order scoring caught us on Version 3). Keep total projected runtime `<= 10.5–10.8h` per Kaggle commit (split folds across runs if larger) and remove/comment out redundant `bench` calls before committing.
4. **Check 4 — Kaggle Settings & No Competing Sessions:** Before clicking **Save & Run All (Commit)**, verify `Accelerator = GPU T4 x2`, `Internet = On`, competition + external datasets attached under **Input**, and **stop any running Interactive GPU Session** in Active Events so it doesn't queue-block or waste quota.
5. **Check 5 — Startup Logs, Output Path & Early Fold Gate:** Inspect the live `/log` within the first 2–5 minutes to confirm no import/OOM/dataset errors, verify outputs write to `/kaggle/working`, and confirm Fold-0 AUC & Spearman diversity (or Fold-0 OOF check) before letting all folds run overnight.

