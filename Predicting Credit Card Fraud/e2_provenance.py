"""E2 step 1 - provenance audit of every stack member (public banks, fork_v1_out, ours).

For each member it records
  split:  fold ids from the source checked row by row against SKF(5, shuffle=True, 42) where the source
          ships them; the documented split otherwise; and a fold-signature test on every member:
          F = variance of the 5 (or 10) fold means of the OOF score / its expected value under no fold
          effect. A member fitted fold by fold on split S has F >> 1 on S and ~1 on unrelated splits.
          F42 (S42), F7 (seed-7 control split), F10 (SKF(10, shuffle, 42), the 10-fold signature).
  es:     whether the OOF model was early-stopped / epoch-selected on the fold it is scored on, from the
          training code (public notebooks pulled to kaggle_out/provenance_nb, local scripts, dataset READMEs).
          GLMs and EBMs (internal validation split) cannot do so by construction.
Keep rule: split S42 5-fold (fold ids match or documented, and F42 > F7, F10 consistent with 5-fold),
es == "no", and not a stack output. Writes analysis/late/e2_provenance.csv.
"""
import json
import os

import numpy as np
import pandas as pd

from common import HERE, OOF_DIR, load
from late_gate import fold_ids
from v52_wide_fp import BASE51

OUT = os.path.join(HERE, "analysis", "late")
PB = os.path.join(HERE, "pub_banks")


def fold_F(z, f, k):
    m = np.array([z[f == j].mean() for j in range(k)])
    return float(m.var(ddof=1) / (z.var() / (len(z) / k)))


def same_partition(a, b):
    """True if fold labelings a and b define the same partition of the rows."""
    ct = pd.crosstab(a, b).to_numpy()
    return bool(((ct > 0).sum(0) == 1).all() and ((ct > 0).sum(1) == 1).all())


# ---- early-stopping evidence by source and member family ------------------------------------------
ES_NB = "kaggle_out/provenance_nb"


def es_rule(name):
    """(es, evidence, stack) for a pool member name."""
    s = name
    if s in ("mk_stack_v10", "wg_oof_stack_reference"):
        return "n/a", "stack output (not a base model)", True
    if s.startswith("gd_"):
        b = s[3:]
        if b.startswith(("glm_",)) or b.startswith("ebm_") or b == "gbe_bag3":
            return "no", "GLM / EBM (internal validation split)", False
        if b.startswith("realmlp"):
            return "yes", "pytabkit RealMLP with X_val = scored fold, use_best_epoch=True (Part 12 code)", False
        if b.startswith("gbn"):
            return "unknown", "GLM-boost MLP: training code not published", False
        return "yes", "GBDT eval_set=(Xb, yb) + early_stopping(300) (megayak recipe; Part 12 code)", False
    if s.startswith("bp_"):
        b = s[3:]
        if b.startswith(("glm_", "slr_")) or b.startswith("ebm_"):
            return "no", "GLM / EBM", False
        if b.startswith(("lgb_", "xgb_")):
            return "yes", "eval_set=[(Xb, yb)] + early_stopping(300) (token-keys notebook)", False
        return "unknown", "neural member: code not published", False
    if s.startswith("md_"):
        b = s[3:]
        if b in ("lazy_glm_joint_96key", "nil_glm_unified_96key", "own_joint_token") or b.startswith("own_ebm"):
            return "no", "GLM / EBM (internal validation_size=0.15)", False
        if b.startswith(("lazy_", "nil_")):
            return "yes", "eval_set=[(Xb, yb)] + early_stopping (lazyyeou / nilanjansaha123 notebooks)", False
        if b.startswith("own_full_"):
            return "yes", "megayak recipe OOF (eval_set=(Xb, yb) + early_stopping(300))", False
        return "yes", "earlier_base_training.py: eval_set=[(xb, y[b])] + early_stopping(250)", False
    if s.startswith("sd_"):
        b = s[3:]
        if b.startswith("v6_"):
            return "n/a", "10-fold member (README)", False
        if b.startswith(("v5_glm", "tabpfn")):
            return "no", "GLM / TabPFN (no training loop)", False
        if b.startswith("v4_"):
            return "no", "README: fixed rounds", False
        return "unknown", "raw_* GBDTs: rounds not documented", False
    if s.startswith("weni_"):
        if "glm" in s:
            return "no", "GLM", False
        return "unknown", "no training code published", False
    if s.startswith("wg_"):
        return "no", "rounds chosen on an inner held split of the training fold (notebook code)", False
    if s.startswith("ax_"):
        if s == "ax_glm_gen":
            return "no", "GLM", False
        return "yes", "megayak GLM-boost recipe (eval_set=(Xb, yb) + early_stopping)", False
    if s == "mk_gpt2" or s == "pub_megayak_lm":
        return "no", "language model, fixed epochs (README / lm_member.py)", False
    if s == "mk_tabpack":
        return "no", "inner 20% split of outer-rest selects checkpoints (provenance.json)", False
    if s.startswith("fk_"):
        return None
    if s.startswith("our_"):
        b = s[4:]
        if b in ("v10_spline_logreg", "v11_ebm", "v25_gpt2"):
            return "no", "spline GLM / EBM / LM with fixed epochs", False
        if b in ("v42_digit_attn", "v46_ftt_plr", "v54_tabm_fp"):
            return "no", "inner holdout of the training fold", False
        if b in ("v16_glm_lgb", "v22_lgb4_raw", "v50_realmlp_fp"):
            return "yes", "early stopping on the scored fold (v16_glm_boost.py / p2_models.py / v50_realmlp_fp.py)", False
        return "n/a", "10-fold member", False
    return "unknown", "", False


FK_NO = {"Spline GLM", "GLM on the encodings", "Joint GLM, full refit", "kNN rate"}


if __name__ == "__main__":
    train, test, y = load()
    n = len(y)
    f42, f7 = fold_ids(y, 42), fold_ids(y, 7)
    from sklearn.model_selection import StratifiedKFold
    f10 = np.empty(n, np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(n), y)):
        f10[va] = k

    # fold ids shipped by sources
    shipped = {}
    gdf = pd.read_csv(os.path.join(PB, "goodpjw2008__s6e11-oof-bank", "folds.csv"))
    assert (gdf["id"].to_numpy() == train["id"].to_numpy()).all()
    shipped["gd_"] = gdf["fold"].to_numpy()
    wgf = pd.read_csv(os.path.join(PB, "wguesdon__s6e11-tree-ensemble-predictions", "folds.csv"))
    print("wg folds.csv columns:", wgf.columns.tolist(), flush=True)
    wid = wgf.columns[0]
    wgf = wgf.set_index(wid).loc[train["id"].to_numpy()]
    shipped["wg_"] = wgf.iloc[:, 0].to_numpy()
    shipped["mk_gpt2"] = np.load(os.path.join(PB, "masayakawamata__s6e11-gpt2-target-first-oof", "fold_ids.npy"))
    shipped["mk_stack_v10"] = np.load(os.path.join(PB, "masayakawamata__s6e11-public-stack-v10-outputs", "fold_ids.npy"))
    tp = np.load(os.path.join(PB, "masayakawamata__s6e11-tabpack-cpu-starter-predictions", "predictions.npz"))
    assert (tp["train_id"] == train["id"].to_numpy()).all()
    shipped["mk_tabpack"] = tp["fold"]
    for k, v in shipped.items():
        print(f"shipped fold ids {k:14s}: {len(np.unique(v))} folds, same partition as S42: {same_partition(v, f42)}", flush=True)

    with open(os.path.join(HERE, "fork_v1_out", "oof_manifest.json")) as f:
        fk_man = json.load(f)

    z = np.load(os.path.join(PB, "cached_wide_pool.npz"))
    names = list(z["names"])
    Zo = z["Z_oof"]
    rows = []

    def add(name, score, source):
        r = es_rule(name)
        if r is None:  # fork member
            title = fk_man[name[3:]]["name"]
            if title in FK_NO:
                r = ("no", f"fork '{title}': GLM / kNN, no early stopping", False)
            elif title in ("RealMLP", "RealMLP digits"):
                r = ("yes", f"fork '{title}': X_val = scored fold, use_best_epoch=True", False)
            else:
                r = ("yes", f"fork '{title}': eval_set=(Xb, yb) + early stopping (fork notebook)", False)
        es, ev, is_stack = r
        ids = next((v for k, v in shipped.items() if name == k or (k.endswith("_") and name.startswith(k))), None)
        match = None if ids is None else same_partition(ids, f42)
        zz = np.asarray(score, np.float64)
        rows.append(dict(member=name, source=source, F42=fold_F(zz, f42, 5), F7=fold_F(zz, f7, 5),
                         F10=fold_F(zz, f10, 10), fold_ids_match=match, es=es, es_evidence=ev, stack=is_stack))

    for j, nm in enumerate(names):
        add(nm, Zo[:, j], nm.split("_")[0])
    for m in list(BASE51) + ["v54_tabm_fp"]:
        add(f"our_{m}", np.load(os.path.join(OOF_DIR, f"{m}_oof.npy")), "our")

    df = pd.DataFrame(rows)
    ten = df["es"].eq("n/a") & df["es_evidence"].str.contains("10-fold")
    # fold-signature verdict: 5-fold S42 if F42 clearly above both controls
    df["sig"] = np.where(df["F42"] > 3 * np.maximum(df["F7"], 1.0), "S42",
                         np.where(df["F10"] > 3 * np.maximum(df["F7"], 1.0), "10-fold?", "weak"))
    split_ok = (df["fold_ids_match"].fillna(True).astype(bool)) & ~ten & (df["sig"] != "10-fold?")
    df["keep"] = split_ok & df["es"].eq("no") & ~df["stack"]

    def why(r):
        if r["stack"]:
            return "stack output"
        if r["fold_ids_match"] is False:
            return "fold ids differ from S42"
        if "10-fold" in r["es_evidence"] or r["sig"] == "10-fold?":
            return "10-fold"
        if r["es"] == "yes":
            return "early-stopped / epoch-selected on scored fold"
        if r["es"] == "unknown":
            return "early stopping not established"
        return ""

    df["excluded_because"] = [why(r) if not r["keep"] else "" for _, r in df.iterrows()]
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "e2_provenance.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 60)
    print(df[["member", "F42", "F7", "F10", "fold_ids_match", "sig", "es", "keep", "excluded_because"]].round(1).to_string(), flush=True)
    print(f"\nkeep {int(df['keep'].sum())} of {len(df)}", flush=True)
    print(df.groupby("source")["keep"].agg(["sum", "count"]).to_string(), flush=True)
    print(df[~df["keep"]].groupby("excluded_because").size().to_string(), flush=True)
