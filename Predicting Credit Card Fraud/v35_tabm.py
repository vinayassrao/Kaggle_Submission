"""v35 - TabM (pytabkit BatchEnsemble NN with piecewise-linear embeddings) on GPU (E:\\envs\\kaggle\\Scripts\\python.exe).
Inputs: 13 raw numerics + 3 log1p numerics + 73 leak-free TE logits (avg of m=20 & m=100) + GLM log-odds (glm_z),
plus categoricals (5 cats, 6 flags, 6 float cents).
5-fold StratifiedKFold(5, shuffle=True, random_state=42), 5% inner stratified holdout per fold for early stopping.
Saves per-fold checkpoints oof/v35_tabm_f{k}_{val,test}.npy so runs can resume cleanly, plus full OOF/test/submission.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pytabkit import TabM_D_Classifier
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import CATS, DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import FLOATS, build_key_store, encode_keys, glm_base_matrix, safe_logit

NAME = "v35_tabm"
t0 = time.time()
train, test, y = load()
n = len(train)
knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
gbase = glm_base_matrix(train, test)

full_raw = pd.concat([train, test], ignore_index=True)
X_base = full_raw[NUMS].astype(np.float32).copy()
for c in ("amount_usd", "account_balance_usd", "hours_since_last_txn"):
    X_base[f"log_{c}"] = np.log1p(X_base[c].clip(lower=0))
cat_cols = []
for c in CATS + FLAGS:
    X_base[f"cat_{c}"] = full_raw[c].astype(str); cat_cols.append(f"cat_{c}")
for c in FLOATS:
    X_base[f"cents_{c}"] = (np.rint(full_raw[c].to_numpy() * 100).astype(np.int64) % 100).astype(str); cat_cols.append(f"cents_{c}")
for c in cat_cols:
    X_base[c] = X_base[c].astype("category")

Xtr_base = X_base.iloc[:n].reset_index(drop=True)
Xte_base = X_base.iloc[n:].reset_index(drop=True)


def prep(tr, va, smooth, teseed):
    Ea, Eb, Et = encode_keys(kmat, ncat, y, n, tr, va, smooth=smooth, teseed=teseed)
    sc = StandardScaler().fit(safe_logit(Ea))
    Xa_g = np.hstack([sc.transform(safe_logit(Ea)), gbase[tr]])
    Xb_g = np.hstack([sc.transform(safe_logit(Eb)), gbase[va]])
    Xt_g = np.hstack([sc.transform(safe_logit(Et)), gbase[n:]])
    m = LogisticRegression(C=0.3, max_iter=300, tol=1e-7, solver="newton-cholesky").fit(Xa_g, y[tr])
    return Ea, Eb, Et, m.decision_function(Xa_g), m.decision_function(Xb_g), m.decision_function(Xt_g)


def add_te(df, E20, E100, g20, g100):
    tez = 0.5 * (safe_logit(E20) + safe_logit(E100))
    extra = pd.DataFrame({f"tez_{nm}": tez[:, j].astype(np.float32) for j, nm in enumerate(knames)}, index=df.index)
    extra["glm_z"] = (0.5 * (g20 + g100)).astype(np.float32)
    return pd.concat([df, extra], axis=1)


folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
oof = np.zeros(n)
test_z = np.zeros(len(test))

for k, (tr, va) in enumerate(folds):
    vp = os.path.join(OOF_DIR, f"{NAME}_f{k}_val.npy")
    tp = os.path.join(OOF_DIR, f"{NAME}_f{k}_test.npy")
    if os.path.exists(vp) and os.path.exists(tp):
        pv, pt = np.load(vp), np.load(tp)
        oof[va] = pv
        test_z += safe_logit(pt) / 5.0
        print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], pv):.5f}", flush=True)
        continue

    ft = time.time()
    Ea20, Eb20, Et20, ga20, gb20, gt20 = prep(tr, va, 20.0, 0)
    Ea100, Eb100, Et100, ga100, gb100, gt100 = prep(tr, va, 100.0, 2)

    Xtm_tr = add_te(Xtr_base.iloc[tr].reset_index(drop=True), Ea20, Ea100, ga20, ga100)
    Xtm_va = add_te(Xtr_base.iloc[va].reset_index(drop=True), Eb20, Eb100, gb20, gb100)
    Xtm_te = add_te(Xte_base.reset_index(drop=True), Et20, Et100, gt20, gt100)

    fit_i, ho_i = train_test_split(np.arange(len(tr)), test_size=0.05, stratify=y[tr], random_state=42 + k)
    tabm = TabM_D_Classifier(device="cuda", random_state=42 + k, batch_size=2048, n_epochs=25, patience=6,
                             allow_amp=True, val_metric_name="1-auc_ovr", verbosity=0)
    tabm.fit(Xtm_tr.iloc[fit_i], y[tr][fit_i], X_val=Xtm_tr.iloc[ho_i], y_val=y[tr][ho_i], cat_col_names=cat_cols)
    pv = tabm.predict_proba(Xtm_va)[:, 1]
    pt = tabm.predict_proba(Xtm_te)[:, 1]
    np.save(vp, pv); np.save(tp, pt)
    oof[va] = pv
    test_z += safe_logit(pt) / 5.0
    print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], pv):.5f}  ({time.time() - ft:.0f}s, total {time.time() - t0:.0f}s)", flush=True)

fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
auc = roc_auc_score(y, oof)
test_pred = expit(test_z)
print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | {time.time() - t0:.0f}s", flush=True)
np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), oof)
np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), test_pred)
ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
pd.DataFrame({"id": ids, TARGET: test_pred}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
log_result(NAME, auc, np.std(fa), time.time() - t0,
           "TabM_D_Classifier (pytabkit, GPU, PWL embeddings) on 73 TE logits (m20/m100) + glm_z + raw + cents + cats, 5% inner holdout")
