"""v50 - 5-fold RealMLP_TD_Classifier on GPU with recovered 20k parametric log-odds,
orig lookup rates, generator balance repeat counts, 1st-decimal digits, Transaction Profiles,
73 TE keys, and GLM logit offset.
"""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from pytabkit import RealMLP_TD_Classifier
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CATS, DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result, raw_features
from fe_keys import build_key_store, encode_keys, glm_base_matrix, safe_logit
from pl_utils import mk_df

NAME = "v50_realmlp_fp"
NF = 5
ORIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orig_20k", "credit_card_fraud_2026.csv")


def build_generator_features(train, test):
    """Build recovered 20k parametric formula + generator fingerprints + transaction profiles (0 train label leakage)."""
    orig = pd.read_csv(ORIG_PATH)
    yo = orig["is_fraud"].to_numpy()
    full = pd.concat([train, test], ignore_index=True)

    def make_orig_X(df):
        out = df[CATS + FLAGS + NUMS].copy()
        hr = df["time_of_day_hour"].to_numpy(int)
        hrs = df["hours_since_last_txn"].to_numpy(float)
        out["night_1_5"] = ((hr >= 1) & (hr <= 5)).astype(float)
        out["hrs_lt_1"] = (hrs < 1.0).astype(float)
        return out

    Xo, Xf = make_orig_X(orig), make_orig_X(full)
    num_c = [c for c in Xo.columns if c not in CATS]
    pre = ColumnTransformer([("n", StandardScaler(), num_c), ("c", OneHotEncoder(handle_unknown="ignore"), CATS)])
    lr_orig = LogisticRegression(C=0.5, max_iter=1000).fit(pre.fit_transform(Xo), yo)
    fp = {"orig_logit": lr_orig.decision_function(pre.transform(Xf)).astype(np.float32)}

    prior = float(yo.mean())
    for c in ["account_balance_usd", "merchant_risk_score", "velocity_score", "customer_age"] + CATS + FLAGS:
        m = orig.groupby(orig[c].astype(str))["is_fraud"].agg(["sum", "size"])
        rate = (m["sum"] + 20.0 * prior) / (m["size"] + 20.0)
        fp[f"orig_te_{c}"] = full[c].astype(str).map(rate).fillna(prior).to_numpy(np.float32)

    for c in ("merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd", "distance_from_home_km"):
        fp[f"d1_{c}"] = (np.floor(full[c].to_numpy(np.float64) * 10 + 1e-6) % 10).astype(np.int32)

    vc_bal = full["account_balance_usd"].value_counts()
    fp["full_bal_cnt"] = np.log1p(full["account_balance_usd"].map(vc_bal).to_numpy(np.float32))
    for gcols in [["merchant_category"], ["merchant_category", "auth_method"], ["channel", "device_type"]]:
        gname = "_".join(gcols)
        for ncol in ["merchant_risk_score", "amount_usd", "velocity_score"]:
            mu = full.groupby(gcols, observed=True)[ncol].transform("mean").to_numpy(np.float32)
            fp[f"{ncol}_diff_{gname}"] = full[ncol].to_numpy(np.float32) - mu

    return pd.DataFrame(fp)


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    fp_df = build_generator_features(train, test)
    raw_tr, raw_te = raw_features(train, test)
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)
    test_rows = np.arange(n, n + nt)
    del raw_tr, raw_te
    gc.collect()

    cat_cols = CATS + [c for c in fp_df.columns if c.startswith("d1_")]
    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n)
    test_p = np.zeros(nt)

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof[va] = z["oof"]
            test_p += z["test_p"] / NF
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue

        Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=50.0, teseed=k + 1)
        sc = StandardScaler().fit(safe_logit(Ea))
        Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
        Xb_g = np.hstack([sc.transform(safe_logit(Eb)), gbase[va]])
        Xt_g = np.hstack([sc.transform(safe_logit(Et)), gbase[n:]])
        glm = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
        ga, gb, gt = glm.decision_function(Xa_g), glm.decision_function(Xb_g), glm.decision_function(Xt_g)

        def build_df(rows, E, g_vec):
            df = mk_df(raw_all, cents, kcnt, knames, rows, E)
            df["glm_z"] = g_vec.astype(np.float32)
            df = pd.concat([df, fp_df.iloc[rows].reset_index(drop=True)], axis=1)
            for c in cat_cols:
                df[c] = df[c].astype(str).astype("category")
            return df

        Xtr = build_df(tr, Ea, ga)
        Xva = build_df(va, Eb, gb)
        Xte = build_df(test_rows, Et, gt)

        torch.manual_seed(42 + k)
        m = RealMLP_TD_Classifier(
            device="cuda", random_state=42 + k, verbosity=0, val_metric_name="1-auc_ovr",
            n_ens=8, n_epochs=16, batch_size=512, use_early_stopping=True,
            early_stopping_additive_patience=3,
        )
        m.fit(Xtr, y[tr], X_val=Xva, y_val=y[va], cat_col_names=cat_cols)
        pv = m.predict_proba(Xva)[:, 1]
        pt = m.predict_proba(Xte)[:, 1]

        oof[va] = pv
        test_p += pt / NF
        np.savez(ckpt, oof=pv, test_p=pt)
        del m, Xtr, Xva, Xte, Ea, Eb, Et
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], pv):.5f} [{time.time() - t0:.0f}s]", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), test_p)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: test_p}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(
        NAME, auc, np.std(fa), time.time() - t0,
        "PyTabKit RealMLP GPU 5f (20k orig_logit + orig_te + bal_cnt + d1 + profiles + 73 TE + glm_z, n_ens=8)",
    )
    print("done", flush=True)
