"""Deterministic validator & cache builder for all external CC0 pub_banks + fork_v1_out OOF/test arrays.
Strictly aligns IDs, checks finiteness & OOF AUC > 0.85, deduplicates identical cross-bank twins,
and stores float32 rank-logits in pub_banks/cached_wide_pool.npz for fast 15-fold nested stacking.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import HERE, load
from fe_keys import rank_logit, safe_logit


def to_score(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
        return arr
    return safe_logit(arr)


def register(pool, aucs, y, name, oof, test, tr_ids=None, te_ids=None, exp_tr_ids=None, exp_te_ids=None):
    oof = np.asarray(oof, dtype=np.float64).ravel()
    test = np.asarray(test, dtype=np.float64).ravel()
    if oof.shape != (len(y),) or test.shape != (len(exp_te_ids),):
        print(f"  SKIP {name}: shape {oof.shape}/{test.shape}", flush=True)
        return
    if not (np.isfinite(oof).all() and np.isfinite(test).all()):
        print(f"  SKIP {name}: non-finite values", flush=True)
        return
    if tr_ids is not None and not (np.asarray(tr_ids) == exp_tr_ids).all():
        print(f"  SKIP {name}: train ID mismatch", flush=True)
        return
    if te_ids is not None and not (np.asarray(te_ids) == exp_te_ids).all():
        print(f"  SKIP {name}: test ID mismatch", flush=True)
        return
    auc = roc_auc_score(y, oof)
    if auc < 0.85:
        print(f"  SKIP {name}: low AUC {auc:.5f}", flush=True)
        return
    pool[name] = (rank_logit(to_score(oof)).astype(np.float32), rank_logit(to_score(test)).astype(np.float32))
    aucs[name] = auc


if __name__ == "__main__":
    train, test, y = load()
    tr_ids, te_ids = train["id"].to_numpy(), test["id"].to_numpy()
    b = os.path.join(HERE, "pub_banks")
    pool, aucs = {}, {}

    # 1. fork_v1_out (40)
    fk_dir = os.path.join(HERE, "fork_v1_out")
    with open(os.path.join(fk_dir, "oof_manifest.json")) as f:
        for k in json.load(f):
            op, tp = os.path.join(fk_dir, f"oof_{k}.npy"), os.path.join(fk_dir, f"test_{k}.npy")
            if os.path.exists(op) and os.path.exists(tp):
                register(pool, aucs, y, f"fk_{k}", np.load(op), np.load(tp), exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    # 2. megayak_lm + weni_bpe (8)
    register(
        pool, aucs, y, "pub_megayak_lm",
        np.load(os.path.join(b, "megayak_lm", "lm_oof.npy")),
        np.load(os.path.join(b, "megayak_lm", "lm_test.npy")),
        exp_tr_ids=tr_ids, exp_te_ids=te_ids,
    )
    wd = os.path.join(b, "weni_bpe")
    for fn in sorted(os.listdir(wd)):
        if fn.startswith("oof_") and fn.endswith(".npy"):
            st = fn[4:-4]
            register(pool, aucs, y, f"weni_{st}", np.load(os.path.join(wd, fn)), np.load(os.path.join(wd, f"test_{st}.npy")), exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    # 3. busyaprime (52 + TabM = 53)
    bp = os.path.join(b, "busyaprime__s6e11-33-own-members")
    bm = pd.read_csv(os.path.join(bp, "manifest.csv"))
    b_oof, b_test = np.load(os.path.join(bp, "oof.npy")), np.load(os.path.join(bp, "test.npy"))
    for j, nm in enumerate(bm["name"]):
        register(pool, aucs, y, f"bp_{nm}", b_oof[:, j], b_test[:, j], exp_tr_ids=tr_ids, exp_te_ids=te_ids)
    register(pool, aucs, y, "bp_tabm", np.load(os.path.join(bp, "tabm_oof.npy")), np.load(os.path.join(bp, "tabm_test.npy")), exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    # 4. goodpjw2008 (70)
    gd = os.path.join(b, "goodpjw2008__s6e11-oof-bank")
    gm = pd.read_csv(os.path.join(gd, "manifest.csv"))
    for nm in gm["name"]:
        op, tp = os.path.join(gd, f"oof_{nm}.npy"), os.path.join(gd, f"test_{nm}.npy")
        if os.path.exists(op) and os.path.exists(tp):
            register(pool, aucs, y, f"gd_{nm}", np.load(op), np.load(tp), exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    # 5. malyshevdanil (32)
    md = os.path.join(b, "malyshevdanil__s6e11-pooled-stack-v9")
    with open(os.path.join(md, "pool_manifest.json")) as f:
        mnames = json.load(f)["names"]
    mz = np.load(os.path.join(md, "pool_bank.npz"))
    for j, nm in enumerate(mnames):
        register(pool, aucs, y, f"md_{nm}", mz["oof"][:, j], mz["test"][:, j], exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    # 6. wguesdon (8)
    wg = os.path.join(b, "wguesdon__s6e11-tree-ensemble-predictions")
    for fn in sorted(os.listdir(wg)):
        if fn.endswith(".npz"):
            z = np.load(os.path.join(wg, fn))
            st = fn[:-4]
            if "oof" in z and "fold_test" in z:
                ft = z["fold_test"]
                tp = ft.mean(axis=0) if ft.ndim == 2 else ft
                register(pool, aucs, y, f"wg_{st}", z["oof"], tp, z["train_id"], z["test_id"], tr_ids, te_ids)
            elif "stack_oof" in z and "stack_test" in z:
                register(pool, aucs, y, f"wg_{st}", z["stack_oof"], z["stack_test"], z["train_id"], z["test_id"], tr_ids, te_ids)
            elif "seed_oof" in z and "fold_test" in z:
                so = z["seed_oof"].mean(axis=0) if z["seed_oof"].ndim == 2 else z["seed_oof"]
                ft = z["fold_test"]
                while ft.ndim > 1:
                    ft = ft.mean(axis=0)
                register(pool, aucs, y, f"wg_{st}", so, ft, z["train_id"], z["test_id"], tr_ids, te_ids)

    # 7. sadamtorres (13)
    sd = os.path.join(b, "sadamtorres__ps-s6e11-tabpfn-gbdt-oof-test-pairs")
    for fn in sorted(os.listdir(sd)):
        if fn.startswith("pair_oof_") and fn.endswith(".csv"):
            st = fn[9:-4]
            tfn = f"pair_test_{st}.csv"
            if os.path.exists(os.path.join(sd, tfn)):
                odf = pd.read_csv(os.path.join(sd, fn)).sort_values("id")
                tdf = pd.read_csv(os.path.join(sd, tfn)).sort_values("id")
                register(pool, aucs, y, f"sd_{st}", odf["is_fraud"].to_numpy(), tdf["is_fraud"].to_numpy(), odf["id"].to_numpy(), tdf["id"].to_numpy(), tr_ids, te_ids)

    # 8. masayakawamata (3) + alexchilton frozen (4)
    mk1 = os.path.join(b, "masayakawamata__s6e11-gpt2-target-first-oof")
    register(pool, aucs, y, "mk_gpt2", np.load(os.path.join(mk1, "oof.npy")), np.load(os.path.join(mk1, "test.npy")), exp_tr_ids=tr_ids, exp_te_ids=te_ids)
    mk2 = os.path.join(b, "masayakawamata__s6e11-public-stack-v10-outputs")
    register(pool, aucs, y, "mk_stack_v10", np.load(os.path.join(mk2, "oof.npy")), np.load(os.path.join(mk2, "test.npy")), exp_tr_ids=tr_ids, exp_te_ids=te_ids)
    mk3 = np.load(os.path.join(b, "masayakawamata__s6e11-tabpack-cpu-starter-predictions", "predictions.npz"))
    register(pool, aucs, y, "mk_tabpack", mk3["oof"], mk3["test"], mk3["train_id"], mk3["test_id"], tr_ids, te_ids)

    ax = os.path.join(b, "alexchilton__s6e11-frozen-public-banks")
    for fn in sorted(os.listdir(ax)):
        if fn.startswith("oof_") and fn.endswith(".npy"):
            st = fn[4:-4]
            rfn = f"refit_{st}.npy"
            if os.path.exists(os.path.join(ax, rfn)):
                register(pool, aucs, y, f"ax_{st}", np.load(os.path.join(ax, fn)), np.load(os.path.join(ax, rfn)), exp_tr_ids=tr_ids, exp_te_ids=te_ids)

    raw_names = list(pool.keys())
    print(f"\nRaw loaded valid pairs: {len(raw_names)}", flush=True)

    # Deduplicate near-identical models (|corr| > 0.9999 on OOF logits) keeping earlier higher-priority source
    kept_names = []
    Z_kept = []
    dups = 0
    for nm in raw_names:
        zo, _ = pool[nm]
        zo_norm = (zo - zo.mean()) / (zo.std() + 1e-12)
        if Z_kept:
            corrs = np.dot(np.vstack(Z_kept), zo_norm) / len(zo)
            mx = float(np.max(corrs))
            if mx > 0.99985:
                dups += 1
                continue
        kept_names.append(nm)
        Z_kept.append(zo_norm)

    print(f"Deduplicated pairs: {len(kept_names)} (dropped {dups} near-identical copies)", flush=True)
    Z_oof = np.column_stack([pool[nm][0] for nm in kept_names]).astype(np.float32)
    Z_test = np.column_stack([pool[nm][1] for nm in kept_names]).astype(np.float32)
    out_path = os.path.join(b, "cached_wide_pool.npz")
    np.savez(out_path, names=np.array(kept_names), Z_oof=Z_oof, Z_test=Z_test, aucs=np.array([aucs[n] for n in kept_names]))
    print(f"Saved {out_path}: Z_oof={Z_oof.shape}, Z_test={Z_test.shape}", flush=True)
    for nm in sorted(kept_names, key=lambda x: -aucs[x])[:15]:
        print(f"  {nm:34s} AUC={aucs[nm]:.5f}", flush=True)
