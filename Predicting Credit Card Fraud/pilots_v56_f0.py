"""Fast Fold-0 sequential GPU pilot: XRFM_D_Classifier vs MLP_PLR_D_Classifier with v50 20k/1M FP + 73 TE + glm_z."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pytabkit import MLP_PLR_D_Classifier, XRFM_D_Classifier
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import CATS, FLAGS, HERE, NUMS, OOF_DIR, load
from fe_keys import FLOATS, build_key_store, glm_base_matrix
from v50_realmlp_fp import build_generator_features
from v54_tabm_fp import add_te_and_fp, prep_te_glm

if __name__ == "__main__":
    t_all = time.time()
    train, test, y = load()
    n = len(train)
    fp_df = build_generator_features(train, test)
    d1_cols = [c for c in fp_df.columns if c.startswith("d1_")]
    for c in d1_cols:
        fp_df[c] = fp_df[c].astype(str).astype("category")

    knames, kmat, _, ncat, _ = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)

    full_raw = pd.concat([train, test], ignore_index=True)
    X_base = full_raw[NUMS].astype(np.float32).copy()
    for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn"):
        X_base[f"log_{c}"] = np.log1p(X_base[c].clip(lower=0))
    cat_cols = []
    for c in CATS + FLAGS:
        col = f"cat_{c}"
        X_base[col] = full_raw[c].astype(str).astype("category")
        cat_cols.append(col)
    for c in FLOATS:
        col = f"cents_{c}"
        X_base[col] = (np.rint(full_raw[c].to_numpy() * 100).astype(np.int64) % 100).astype(str)
        X_base[col] = X_base[col].astype("category")
        cat_cols.append(col)
    all_cat_cols = cat_cols + d1_cols

    Xtr_base = X_base.iloc[:n].reset_index(drop=True)
    fp_tr = fp_df.iloc[:n].reset_index(drop=True)
    del full_raw, X_base, fp_df
    gc.collect()

    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    tr, va = folds[0]

    Za20, Zb20, _, ga20, gb20, _ = prep_te_glm(kmat, ncat, y, n, gbase, tr, va, 20.0, 0)
    Za100, Zb100, _, ga100, gb100, _ = prep_te_glm(kmat, ncat, y, n, gbase, tr, va, 100.0, 2)
    Xtr = add_te_and_fp(Xtr_base.iloc[tr].reset_index(drop=True), fp_tr.iloc[tr], knames, Za20, Za100, ga20, ga100)
    Xva = add_te_and_fp(Xtr_base.iloc[va].reset_index(drop=True), fp_tr.iloc[va], knames, Zb20, Zb100, gb20, gb100)

    oof50 = np.load(os.path.join(OOF_DIR, "v50_realmlp_fp_oof.npy"))[va]
    oof54 = np.load(os.path.join(OOF_DIR, "v54_tabm_fp_oof.npy"))[va]
    oof39 = np.load(os.path.join(OOF_DIR, "v39_pl10_lgb_tree73_oof.npy"))[va]
    print(f"REF Fold0 (5f): v50={roc_auc_score(y[va], oof50):.5f} | v54={roc_auc_score(y[va], oof54):.5f} | v39={roc_auc_score(y[va], oof39):.5f}", flush=True)

    fit_i, ho_i = train_test_split(np.arange(len(tr)), test_size=0.10, stratify=y[tr], random_state=42)

    # Pilot 1: XRFM_D_Classifier
    t0 = time.time()
    try:
        xrfm = XRFM_D_Classifier(device="cuda", random_state=42, verbosity=1, time_limit_s=240, max_leaf_samples=20000)
        xrfm.fit(Xtr.iloc[fit_i], y[tr][fit_i], X_val=Xtr.iloc[ho_i], y_val=y[tr][ho_i], cat_col_names=all_cat_cols)
        pv = xrfm.predict_proba(Xva)[:, 1]
        print(f"PILOT XRFM     : AUC={roc_auc_score(y[va], pv):.5f} | Sp50={spearmanr(pv, oof50).statistic:.4f} | Sp54={spearmanr(pv, oof54).statistic:.4f} | Sp39={spearmanr(pv, oof39).statistic:.4f} | {time.time()-t0:.1f}s", flush=True)
        del xrfm
    except Exception as e:
        print(f"PILOT XRFM FAILED: {e}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # Pilot 2: MLP_PLR_D_Classifier
    t0 = time.time()
    try:
        mlp = MLP_PLR_D_Classifier(
            device="cuda", random_state=42, verbosity=0, val_metric_name="1-auc_ovr",
            batch_size=2048, max_epochs=25, es_patience=6,
        )
        mlp.fit(Xtr.iloc[fit_i], y[tr][fit_i], X_val=Xtr.iloc[ho_i], y_val=y[tr][ho_i], cat_col_names=all_cat_cols)
        pv = mlp.predict_proba(Xva)[:, 1]
        print(f"PILOT MLP_PLR  : AUC={roc_auc_score(y[va], pv):.5f} | Sp50={spearmanr(pv, oof50).statistic:.4f} | Sp54={spearmanr(pv, oof54).statistic:.4f} | Sp39={spearmanr(pv, oof39).statistic:.4f} | {time.time()-t0:.1f}s", flush=True)
        del mlp
    except Exception as e:
        print(f"PILOT MLP_PLR FAILED: {e}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
