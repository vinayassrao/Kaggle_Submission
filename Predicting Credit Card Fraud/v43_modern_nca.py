"""v43 - 5-fold ModernNCA (PLR + metric-space soft nearest-neighbor attention, Ye et al. ICLR 2025) on GPU."""
import gc
import os
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from common import DATA, NUMS, OOF_DIR, SUB_DIR, TARGET, load, log_result
from fe_keys import build_key_store, encode_keys, glm_base_matrix, safe_logit

DEV = "cuda"
NAME, EPOCHS, Q_BS, SEEDS = "v43_modern_nca", 9, 2048, [42, 137]


class ModernNCA(nn.Module):
    def __init__(self, d_in, d_emb=128, n_freq=8):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d_in, n_freq) * 0.2)
        self.proj = nn.Linear(d_in * 2 * n_freq, 256)
        self.net = nn.Sequential(
            nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, d_emb),
        )
        self.log_temp = nn.Parameter(torch.tensor(0.0))

    def encode(self, x):
        v = 2 * np.pi * x.unsqueeze(-1) * self.w.unsqueeze(0)
        pe = torch.cat([torch.cos(v), torch.sin(v)], dim=-1).reshape(x.shape[0], -1)
        return F.normalize(self.net(self.proj(pe)), dim=-1)


def score_banks(model, X_bank, y_bank, X_q, prior_shift, n_bags=10, seed=0):
    model.eval()
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    pos_idx = torch.where(y_bank == 1)[0]
    neg_idx = torch.where(y_bank == 0)[0]
    temp = float(torch.exp(model.log_temp).clamp(-2, 4).item()) * 10.0
    n_neg = min(24576, len(neg_idx))
    log_bank_shift = np.log(len(pos_idx) / n_neg)
    with torch.inference_mode():
        zq = torch.cat([model.encode(X_q[i:i + 4096]).float() for i in range(0, len(X_q), 4096)], 0)
        out = torch.zeros(len(X_q), device=DEV)
        for _ in range(n_bags):
            cn = neg_idx[torch.randint(len(neg_idx), (n_neg,), device=DEV, generator=g)]
            ci = torch.cat([pos_idx, cn]); cy = y_bank[ci]
            zc = torch.cat([model.encode(X_bank[ci[i:i + 4096]]).float() for i in range(0, len(ci), 4096)], 0)
            parts = []
            for i in range(0, len(X_q), 4096):
                w = torch.softmax((zq[i:i + 4096] @ zc.T) * temp, dim=-1)
                pp = (w * cy[None, :]).sum(-1).clamp(1e-6, 1 - 1e-6)
                parts.append(torch.log(pp / (1 - pp)) - log_bank_shift + prior_shift)
            out += torch.cat(parts) / n_bags
    return out.cpu().numpy()


def run_seed(X_tr, y_tr, X_va, y_va, X_te, seed):
    torch.manual_seed(seed)
    Xt_g = torch.as_tensor(X_tr, device=DEV); Yt_g = torch.as_tensor(y_tr, dtype=torch.float32, device=DEV)
    Xv_g = torch.as_tensor(X_va, device=DEV) if X_va is not None else None
    Xte_g = torch.as_tensor(X_te, device=DEV)
    pos_idx = torch.where(Yt_g == 1)[0]; neg_idx = torch.where(Yt_g == 0)[0]
    pi_true = float(y_tr.mean()); prior_shift = float(np.log(pi_true / (1 - pi_true)))
    ctx_p, ctx_n = 1024, 3072
    log_bank_shift = np.log(ctx_p / ctx_n)

    m = ModernNCA(X_tr.shape[1], d_emb=128, n_freq=8).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=EPOCHS, steps_per_epoch=int(np.ceil(len(X_tr) / Q_BS)))
    best_auc, best_st = -1.0, None
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(X_tr), device=DEV)
        for i in range(0, len(X_tr), Q_BS):
            qi = perm[i:i + Q_BS]
            cp = pos_idx[torch.randint(len(pos_idx), (ctx_p,), device=DEV)]
            cn = neg_idx[torch.randint(len(neg_idx), (ctx_n,), device=DEV)]
            ci = torch.cat([cp, cn]); cy = Yt_g[ci]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zq = m.encode(Xt_g[qi]); zc = m.encode(Xt_g[ci])
                sim = (zq @ zc.T).float() * torch.exp(m.log_temp.float().clamp(-2, 4)) * 10.0
                sim = sim.masked_fill(qi[:, None] == ci[None, :], -1e4)
                w = torch.softmax(sim, dim=-1)
                pp = (w * cy[None, :]).sum(-1).clamp(1e-6, 1 - 1e-6)
                logit_adj = torch.log(pp / (1 - pp)) - log_bank_shift + prior_shift
                loss = F.binary_cross_entropy_with_logits(logit_adj, Yt_g[qi])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sch.step()
        if X_va is not None and ep >= 3:
            pv = score_banks(m, Xt_g, Yt_g, Xv_g, prior_shift, n_bags=6, seed=seed + ep)
            a = roc_auc_score(y_va, pv)
            if a > best_auc:
                best_auc = a; best_st = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if X_va is not None:
        m.load_state_dict(best_st)
        pv = score_banks(m, Xt_g, Yt_g, Xv_g, prior_shift, n_bags=12, seed=seed + 100)
    else:
        pv = None
    pt = score_banks(m, Xt_g, Yt_g, Xte_g, prior_shift, n_bags=12, seed=seed + 200)
    del m, Xt_g, Yt_g, Xv_g, Xte_g, opt, sch
    gc.collect(); torch.cuda.empty_cache()
    return pv, pt


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    knames, kmat, kcnt, ncat, cents = build_key_store(train, test)
    gbase = glm_base_matrix(train, test)
    raw_num = np.hstack([train[NUMS].to_numpy(np.float32), cents[:n].astype(np.float32), np.log1p(kcnt[:n, :60].astype(np.float32))])
    raw_num_te = np.hstack([test[NUMS].to_numpy(np.float32), cents[n:].astype(np.float32), np.log1p(kcnt[n:, :60].astype(np.float32))])

    std = lambda z: (z - z.mean()) / (z.std() + 1e-12)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n); test_z = np.zeros(nt)

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt); oof[va] = z["zv"]; test_z += z["zt"] / 5.0
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue
        Ea20, Eb20, Et20 = encode_keys(kmat, ncat, y, n, tr, va, smooth=20.0, teseed=0)
        Ea100, Eb100, Et100 = encode_keys(kmat, ncat, y, n, tr, va, smooth=100.0, teseed=2)
        te_tr = 0.5 * (safe_logit(Ea20) + safe_logit(Ea100))
        te_va = 0.5 * (safe_logit(Eb20) + safe_logit(Eb100))
        te_te = 0.5 * (safe_logit(Et20) + safe_logit(Et100))
        qt = QuantileTransformer(n_quantiles=2000, output_distribution="normal", random_state=42)
        Xtr = np.hstack([qt.fit_transform(raw_num[tr]).astype(np.float32), te_tr.astype(np.float32), gbase[tr, 13:]])
        Xva = np.hstack([qt.transform(raw_num[va]).astype(np.float32), te_va.astype(np.float32), gbase[va, 13:]])
        Xte = np.hstack([qt.transform(raw_num_te).astype(np.float32), te_te.astype(np.float32), gbase[n:, 13:]])
        sc = StandardScaler().fit(Xtr)
        Xtr = np.clip(sc.transform(Xtr), -8, 8).astype(np.float32)
        Xva = np.clip(sc.transform(Xva), -8, 8).astype(np.float32)
        Xte = np.clip(sc.transform(Xte), -8, 8).astype(np.float32)

        zv = np.zeros(len(va)); zt = np.zeros(nt)
        for s in SEEDS:
            pv, pt = run_seed(Xtr, y[tr], Xva, y[va], Xte, s)
            zv += std(pv) / len(SEEDS); zt += std(pt) / len(SEEDS)
            print(f"  fold {k + 1} seed {s}: AUC {roc_auc_score(y[va], pv):.5f} [{time.time() - t0:.0f}s]", flush=True)
        oof[va] = zv; test_z += zt / 5.0
        np.savez(ckpt, zv=zv, zt=zt)
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], zv):.5f}", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), sig(oof))
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), sig(test_z))

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: sig(test_z)}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0, "ModernNCA PLR+metric softmax neighbor attention 5-fold, 2 seeds, 12x bagged bank")
    print("done", flush=True)
