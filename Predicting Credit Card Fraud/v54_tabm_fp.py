"""v54 - 5-fold TabM_D_Classifier on GPU adding recovered 20k generator rule + 1M fingerprints + profiles.
Reuses build_generator_features from v50_realmlp_fp and 73-key GLM-boost inputs from v35_tabm,
with 10% inner stratified holdout and fold-standardized test logits.
"""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pytabkit import TabM_D_Classifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import CATS, DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit
from v50_realmlp_fp import build_generator_features

NAME = "v54_tabm_fp"
NF = 5


def prep_te_glm(kmat, ncat, y, n, gbase, tr, va, smooth, teseed):
    Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
    Za, Zb, Zt = safe_logit(Ea), safe_logit(Eb), safe_logit(Et)
    sc = StandardScaler().fit(Za)
    Xa_g = np.hstack([sc.transform(Za), gbase[tr]])
    Xb_g = np.hstack([sc.transform(Zb), gbase[va]])
    Xt_g = np.hstack([sc.transform(Zt), gbase[n:]])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
    return Za, Zb, Zt, m.decision_function(Xa_g), m.decision_function(Xb_g), m.decision_function(Xt_g)


def add_te_and_fp(base_df, fp_slice, knames, Z20, Z100, g20, g100):
    tez = 0.5 * (Z20 + Z100)
    extra = pd.DataFrame({f"tez_{nm}": tez[:, j].astype(np.float32) for j, nm in enumerate(knames)}, index=base_df.index)
    extra["glm_z"] = (0.5 * (g20 + g100)).astype(np.float32)
    return pd.concat([base_df, fp_slice.reset_index(drop=True), extra], axis=1)


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)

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
    Xte_base = X_base.iloc[n:].reset_index(drop=True)
    fp_tr = fp_df.iloc[:n].reset_index(drop=True)
    fp_te = fp_df.iloc[n:].reset_index(drop=True)
    del full_raw, X_base, fp_df
    gc.collect()

    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n)
    test_z = np.zeros(nt)

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            pv, pt = z["oof"], z["test_p"]
            oof[va] = pv
            zt = safe_logit(pt)
            test_z += ((zt - zt.mean()) / (zt.std() + 1e-12)) / NF
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], pv):.5f}", flush=True)
            continue

        ft = time.time()
        Za20, Zb20, Zt20, ga20, gb20, gt20 = prep_te_glm(kmat, ncat, y, n, gbase, tr, va, 20.0, 0)
        Za100, Zb100, Zt100, ga100, gb100, gt100 = prep_te_glm(kmat, ncat, y, n, gbase, tr, va, 100.0, 2)

        Xtm_tr = add_te_and_fp(Xtr_base.iloc[tr].reset_index(drop=True), fp_tr.iloc[tr], knames, Za20, Za100, ga20, ga100)
        Xtm_va = add_te_and_fp(Xtr_base.iloc[va].reset_index(drop=True), fp_tr.iloc[va], knames, Zb20, Zb100, gb20, gb100)
        Xtm_te = add_te_and_fp(Xte_base, fp_te, knames, Zt20, Zt100, gt20, gt100)

        fit_i, ho_i = train_test_split(np.arange(len(tr)), test_size=0.10, stratify=y[tr], random_state=42 + k)
        torch.manual_seed(42 + k)
        tabm = TabM_D_Classifier(
            device="cuda", random_state=42 + k, batch_size=2048, n_epochs=30, patience=7,
            allow_amp=True, val_metric_name="1-auc_ovr", verbosity=0,
        )
        tabm.fit(
            Xtm_tr.iloc[fit_i], y[tr][fit_i],
            X_val=Xtm_tr.iloc[ho_i], y_val=y[tr][ho_i],
            cat_col_names=all_cat_cols,
        )
        pv = tabm.predict_proba(Xtm_va)[:, 1]
        pt = tabm.predict_proba(Xtm_te)[:, 1]
        np.savez(ckpt, oof=pv, test_p=pt)
        oof[va] = pv
        zt = safe_logit(pt)
        test_z += ((zt - zt.mean()) / (zt.std() + 1e-12)) / NF
        del tabm, Xtm_tr, Xtm_va, Xtm_te
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], pv):.5f} ({time.time() - ft:.0f}s, total {time.time() - t0:.0f}s)", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    test_pred = expit(test_z)
    print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), test_pred)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: test_pred}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(
        NAME, auc, np.std(fa), time.time() - t0,
        "TabM_D_Classifier GPU 5f (20k orig_logit + orig_te + bal_cnt + d1 + profiles + 73 TE m20/m100 + glm_z, 10% holdout)",
    )
    print("done", flush=True)
