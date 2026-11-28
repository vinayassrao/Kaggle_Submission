"""v46 - 5-fold 2-seed NO-TE FTTransformerPLR (Periodic Linear Embeddings + Transformer) on GPU bf16."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import QuantileTransformer

from common import DATA, FLAGS, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import FLOATS, build_key_store

DEV = "cuda"
NAME = "v46_ftt_plr"
NF = 5
EPOCHS = 10
BATCH = 2048
SEEDS = [42, 137]
D_TOK = 48
N_FREQ = 8
N_LAYERS = 2
N_HEADS = 4


def build_inputs(train, test):
    """Build pure NO-TE numerical matrix and packed categorical token indices."""
    full = pd.concat([train, test], ignore_index=True)
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)

    parts = [full[NUMS].to_numpy(np.float32)]
    for col in ("amount_usd", "hours_since_last_txn", "distance_from_home_km"):
        parts.append(np.log1p(np.clip(full[col].to_numpy(np.float32), 0, None))[:, None])
    parts.append(cents.astype(np.float32))
    parts.append(np.log1p(kcnt[:, :24]).astype(np.float32))
    parts.append(full[FLAGS].sum(1).to_numpy(np.float32)[:, None])
    parts.append((
        full["amount_usd"].to_numpy(np.float32)
        / (np.clip(full["account_balance_usd"].to_numpy(np.float32), 0, None) + 1.0)
    )[:, None])
    parts.append((
        full["merchant_risk_score"].to_numpy(np.float32)
        * full["velocity_score"].to_numpy(np.float32)
    )[:, None])
    X_num_raw = np.hstack(parts).astype(np.float32)

    sel = [
        j for j, nm in enumerate(knames)
        if (j < 24 or "__cents" in nm or "__lead1" in nm or "__lead2" in nm) and ncat[j] <= 1200
    ]
    cat_sizes = [int(ncat[j]) for j in sel]
    offsets = np.cumsum([0] + cat_sizes[:-1], dtype=np.int64)
    X_cat = (kmat[:, sel].astype(np.int64) + offsets[None, :]).astype(np.int64)
    total_cat = int(sum(cat_sizes))
    return X_num_raw, X_cat, total_cat, len(sel)


class FTTransformerPLR(nn.Module):
    def __init__(self, n_num, total_cat, d_tok=D_TOK, n_freq=N_FREQ, n_layers=N_LAYERS, n_heads=N_HEADS):
        super().__init__()
        self.plr_w = nn.Parameter(torch.randn(n_num, n_freq) * 0.2)
        self.num_proj_w = nn.Parameter(torch.empty(n_num, 2 * n_freq, d_tok))
        nn.init.xavier_uniform_(self.num_proj_w)
        self.num_proj_b = nn.Parameter(torch.zeros(n_num, d_tok))
        self.cat_emb = nn.Embedding(total_cat, d_tok)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d_tok))
        nn.init.normal_(self.cls_tok, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_tok, nhead=n_heads, dim_feedforward=d_tok * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_tok)
        self.head = nn.Sequential(
            nn.Linear(d_tok, d_tok), nn.GELU(), nn.Dropout(0.15), nn.Linear(d_tok, 1),
        )

    def forward(self, x_num, x_cat):
        v = 2.0 * np.pi * x_num.unsqueeze(-1) * self.plr_w.unsqueeze(0)
        pe = torch.cat([torch.cos(v), torch.sin(v)], dim=-1)
        t_num = torch.einsum("bnf,nfd->bnd", pe, self.num_proj_w) + self.num_proj_b.unsqueeze(0)
        t_cat = self.cat_emb(x_cat)
        cls = self.cls_tok.expand(x_num.shape[0], -1, -1)
        toks = torch.cat([cls, t_num, t_cat], dim=1)
        h = self.norm(self.tr(toks)[:, 0])
        return self.head(h).squeeze(1)


def predict_idx(net, Xn_norm, Xc, idx):
    net.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 4096):
            sl = idx[i:i + 4096]
            xn = torch.as_tensor(Xn_norm[sl], device=DEV)
            xc = torch.as_tensor(Xc[sl], device=DEV)
            out.append(net(xn, xc).float().cpu().numpy())
    return np.concatenate(out)


def fit_fold(X_num_raw, X_cat, y, rows, n_num, total_cat, seed, epochs=EPOCHS, holdout=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if holdout:
        fit_rows, ho_rows = train_test_split(rows, test_size=0.05, stratify=y[rows], random_state=seed)
    else:
        fit_rows, ho_rows = rows, None

    qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", subsample=200000, random_state=seed)
    qt.fit(X_num_raw[fit_rows])
    Xn_norm = np.clip(qt.transform(X_num_raw), -8.0, 8.0).astype(np.float32)

    net = FTTransformerPLR(n_num, total_cat).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(fit_rows) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.15)
    lossf = nn.BCEWithLogitsLoss()

    Xng = torch.as_tensor(Xn_norm[fit_rows], device=DEV)
    Xcg = torch.as_tensor(X_cat[fit_rows], device=DEV)
    yg = torch.as_tensor(y[fit_rows], dtype=torch.float32, device=DEV)

    best, best_ep, best_state = -1.0, epochs, None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(len(fit_rows)), device=DEV)
        for i in range(0, len(fit_rows), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(net(Xng[b], Xcg[b]), yg[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if holdout:
            a = roc_auc_score(y[ho_rows], predict_idx(net, Xn_norm, X_cat, ho_rows))
            if a > best:
                best, best_ep = a, ep
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    if holdout:
        net.load_state_dict(best_state)
    del Xng, Xcg, yg, opt, sched
    torch.cuda.empty_cache()
    return net, Xn_norm, best_ep


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    X_num_raw, X_cat, total_cat, n_cat = build_inputs(train, test)
    n_num = X_num_raw.shape[1]
    del train, test
    gc.collect()
    print(f"{NAME}: n_num={n_num}, n_cat={n_cat}, total_cat={total_cat}, d_tok={D_TOK}, bf16 batch={BATCH}", flush=True)

    std = lambda z: (z - z.mean()) / (z.std() + 1e-12)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    folds = list(StratifiedKFold(NF, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n)
    test_z = np.zeros(nt)
    eps = []
    TEST = np.arange(n, n + nt)

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof[va] = z["zv"]
            test_z += z["zt"] / NF
            eps.extend(z["eps"].tolist())
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue

        zv = np.zeros(len(va))
        zt = np.zeros(nt)
        feps = []
        for s in SEEDS:
            net, Xn_norm, ep = fit_fold(X_num_raw, X_cat, y, tr, n_num, total_cat, s)
            feps.append(ep)
            pv = predict_idx(net, Xn_norm, X_cat, va)
            pt = predict_idx(net, Xn_norm, X_cat, TEST)
            zv += std(pv) / len(SEEDS)
            zt += std(pt) / len(SEEDS)
            del net, Xn_norm
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  fold {k + 1} seed {s}: AUC {roc_auc_score(y[va], pv):.5f} (best ep {ep}) [{time.time() - t0:.0f}s]", flush=True)

        oof[va] = zv
        test_z += zt / NF
        eps.extend(feps)
        np.savez(ckpt, zv=zv, zt=zt, eps=np.array(feps))
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], zv):.5f}", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | eps {eps} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), sig(oof))
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), sig(test_z))

    ne = int(round(np.mean(eps)))
    ft_parts = []
    for s in SEEDS:
        net, Xn_norm, _ = fit_fold(X_num_raw, X_cat, y, np.arange(n), n_num, total_cat, s, epochs=ne, holdout=False)
        ft_parts.append(std(predict_idx(net, Xn_norm, X_cat, TEST)))
        del net, Xn_norm
        gc.collect()
        torch.cuda.empty_cache()
    final_test = sig(np.mean(ft_parts, axis=0))
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(
        NAME, auc, np.std(fa), time.time() - t0,
        f"NO-TE FTTransformerPLR (49 PLR nums + {n_cat} cats, d={D_TOK}, {N_LAYERS}L) bf16 2 seeds, full refit {ne}ep",
    )
    print("done", flush=True)
