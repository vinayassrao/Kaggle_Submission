"""Fast Fold-0 sequential GPU pilot gate: Pilot A2 (XGB lg4 w=0.50 vs 0.25) + Pilot C (FTT_PLR + R2 PL)."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import QuantileTransformer

from common import OOF_DIR, load, raw_features
from fe_keys import build_key_store
from pl_utils import r2_fold_teacher
from v45_xgb_raw_pl10_gpu import build_note_frame
from v46_ftt_plr import FTTransformerPLR, build_inputs

DEV = "cuda"


def report(name, pred, y_va, oof39, oof25, oof46, dt):
    auc = roc_auc_score(y_va, pred)
    sp39 = spearmanr(pred, oof39).statistic
    sp25 = spearmanr(pred, oof25).statistic
    sp46 = spearmanr(pred, oof46).statistic
    print(f"RESULT {name:26s} | AUC={auc:.5f} | Sp_v39={sp39:.5f} | Sp_v25={sp25:.5f} | Sp_v46={sp46:.5f} | {dt:.1f}s", flush=True)


if __name__ == "__main__":
    t_all = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    folds = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(n), y))
    tr, va = folds[0]
    test_rows = np.arange(n, n + nt)
    p_te0, _ = r2_fold_teacher(0)

    oof39 = np.load(os.path.join(OOF_DIR, "v39_pl10_lgb_tree73_oof.npy"))[va]
    oof25 = np.load(os.path.join(OOF_DIR, "v25_gpt2_oof.npy"))[va]
    oof46 = np.load(os.path.join(OOF_DIR, "v46_ftt_plr_oof.npy"))[va]
    oof22 = np.load(os.path.join(OOF_DIR, "v22_lgb4_raw_oof.npy"))[va]
    print(f"REF 10f Fold 0: v39={roc_auc_score(y[va], oof39):.5f} | v46={roc_auc_score(y[va], oof46):.5f} | v22={roc_auc_score(y[va], oof22):.5f}", flush=True)

    # --- PILOT A2: XGB lg4 w_pl=0.50 (compare to w_pl=0.25 0.94780) ---
    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    knames, kmat, kcnt, _, cents = build_key_store(train, test)
    X_xgb = build_note_frame(train, test, raw_all, knames, kmat, kcnt, cents)
    X_xgb = X_xgb.drop(columns=[c for c in X_xgb.columns if c.startswith("dkey_")])
    del raw_tr, raw_te, raw_all, kmat, kcnt, cents
    gc.collect()

    t0 = time.time()
    rows = np.concatenate([tr, test_rows])
    y_loc = np.concatenate([y[tr].astype(np.float64), p_te0])
    w_loc = np.concatenate([np.ones(len(tr)), np.full(nt, 0.50)])
    dtr = xgb.DMatrix(X_xgb.iloc[rows], label=y_loc, weight=w_loc, enable_categorical=True)
    dva = xgb.DMatrix(X_xgb.iloc[va], label=y[va], enable_categorical=True)
    params = dict(
        objective="binary:logistic", eval_metric="auc", grow_policy="lossguide",
        max_depth=0, max_leaves=4, learning_rate=0.03, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=2.0,
        tree_method="hist", device="cuda", max_cat_to_onehot=16, seed=42,
    )
    bst = xgb.train(params, dtr, num_boost_round=15000, evals=[(dva, "va")], early_stopping_rounds=250, verbose_eval=False)
    it = bst.best_iteration + 1
    pv = bst.predict(dva, iteration_range=(0, it))
    print(f"  XGB lg4_w050: trees={it}", flush=True)
    report("PilotA2_XGB_lg4_w050", pv, y[va], oof39, oof25, oof46, time.time() - t0)
    del dtr, dva, bst, X_xgb
    gc.collect()

    # --- PILOT C: FTTransformerPLR NO-TE + Round-2 leak-free PL (10f Fold 0) ---
    t0 = time.time()
    Xn_raw, Xc, total_cat, n_cat = build_inputs(train, test)
    n_num = Xn_raw.shape[1]
    fit_rows, ho_rows = train_test_split(tr, test_size=0.05, stratify=y[tr], random_state=42)
    qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", subsample=200000, random_state=42)
    qt.fit(Xn_raw[fit_rows])
    Xn_norm = np.clip(qt.transform(Xn_raw), -8.0, 8.0).astype(np.float32)

    aug_rows = np.concatenate([fit_rows, test_rows])
    y_aug = np.concatenate([y[fit_rows].astype(np.float32), p_te0.astype(np.float32)])
    w_aug = np.concatenate([np.ones(len(fit_rows), np.float32), np.full(nt, 0.30, np.float32)])

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    net = FTTransformerPLR(n_num, total_cat, d_tok=48, n_layers=2).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs, batch = 10, 2048
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=epochs * int(np.ceil(len(aug_rows) / batch)), pct_start=0.15)
    Xng = torch.as_tensor(Xn_norm[aug_rows], device=DEV)
    Xcg = torch.as_tensor(Xc[aug_rows], device=DEV)
    yg = torch.as_tensor(y_aug, device=DEV)
    wg = torch.as_tensor(w_aug, device=DEV)

    def pred(idx):
        net.eval()
        out = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(idx), 4096):
                sl = idx[i:i + 4096]
                out.append(net(torch.as_tensor(Xn_norm[sl], device=DEV), torch.as_tensor(Xc[sl], device=DEV)).float().cpu().numpy())
        return np.concatenate(out)

    best, best_ep, best_st = -1.0, 1, None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(len(aug_rows)), device=DEV)
        for i in range(0, len(aug_rows), batch):
            b = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.binary_cross_entropy_with_logits(net(Xng[b], Xcg[b]), yg[b], weight=wg[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        ho_a = roc_auc_score(y[ho_rows], pred(ho_rows))
        if ho_a > best:
            best, best_ep = ho_a, ep
            best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_st)
    pv_ft = expit(pred(va))
    vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"  FTT+PL best_ep={best_ep} (ho={best:.5f}), peak VRAM={vram:.2f} GB", flush=True)
    report("PilotC_FTT_PLR_PL0.3", pv_ft, y[va], oof39, oof25, oof46, time.time() - t0)
    print(f"PILOTS DONE in {time.time() - t_all:.1f}s", flush=True)
