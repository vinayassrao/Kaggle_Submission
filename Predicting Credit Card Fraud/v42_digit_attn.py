"""v42 - NO-TE 1-D Char/Digit CNN + 2-layer 4-head Self-Attention over field positions on GPU."""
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

from common import CATS, DATA, FLAGS, OOF_DIR, SUB_DIR, TARGET, load, log_result

DEV = "cuda"
NAME, EPOCHS, BATCH, SEEDS = "v42_digit_attn", 13, 1024, [42, 137]
FMT = [
    ("amount_usd", "{:08.2f}"), ("hours_since_last_txn", "{:05.2f}"), ("distance_from_home_km", "{:05.2f}"),
    ("account_balance_usd", "{:08.2f}"), ("velocity_score", "{:04.1f}"), ("merchant_risk_score", "{:05.1f}"),
    ("txn_count_last_24h", "{:02d}"), ("card_age_months", "{:02d}"), ("customer_age", "{:02d}"),
    ("cvv_retry_count", "{:01d}"), ("time_of_day_hour", "{:02d}"), ("day_of_week", "{:01d}"), ("prior_disputes", "{:01d}"),
]


def build_seq(full):
    chars = list("0123456789.|")
    vocab = {c: i + 1 for i, c in enumerate(chars)}
    parts = []
    for c, f in FMT:
        s = full[c].map(lambda v: f.format(int(v) if "d" in f else float(v)))
        parts.append(np.array([[vocab[ch] for ch in v] + [vocab["|"]] for v in s], dtype=np.int16))
    for c in CATS + FLAGS:
        codes, uniq = pd.factorize(full[c].astype(str))
        base = len(vocab) + 1
        for u in uniq:
            vocab[f"{c}={u}"] = base
            base += 1
        parts.append(np.array([vocab[f"{c}={u}"] for u in uniq], dtype=np.int16)[codes][:, None])
    seq = np.hstack(parts).astype(np.int64)
    return seq, len(vocab) + 1, seq.shape[1]


class Res(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.GELU(),
            nn.Conv1d(c, c, k, padding=k // 2), nn.BatchNorm1d(c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.f(x))


class DigitAttnNet(nn.Module):
    def __init__(self, vocab_sz, seq_len, d=64, c=128):
        super().__init__()
        self.seq_len = seq_len
        self.tok, self.pos = nn.Embedding(vocab_sz, d), nn.Embedding(seq_len, d)
        self.inp = nn.Conv1d(d, c, 1)
        self.blocks = nn.Sequential(Res(c, 3), Res(c, 5), Res(c, 3))
        enc = nn.TransformerEncoderLayer(d_model=c, nhead=4, dim_feedforward=256, dropout=0.1,
                                          activation="gelu", batch_first=True, norm_first=True)
        self.attn = nn.TransformerEncoder(enc, num_layers=2)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Sequential(nn.Linear(2 * c, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(self.seq_len, device=x.device))[None]
        h = self.blocks(self.inp(h.transpose(1, 2))).transpose(1, 2)
        h = self.norm(self.attn(h))
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1)).squeeze(1)


def predict(net, seq_arr, idx):
    net.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 4096):
            out.append(net(torch.as_tensor(seq_arr[idx[i:i + 4096]], device=DEV)).float().cpu().numpy())
    return np.concatenate(out)


def fit_fold(seq_arr, y, rows, vocab_sz, seq_len, seed, epochs=EPOCHS, holdout=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if holdout:
        fit_rows, ho_rows = train_test_split(rows, test_size=0.05, stratify=y[rows], random_state=seed)
    else:
        fit_rows, ho_rows = rows, None
    net = DigitAttnNet(vocab_sz, seq_len).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(fit_rows) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.15)
    lossf = nn.BCEWithLogitsLoss()
    Xg = torch.as_tensor(seq_arr[fit_rows], device=DEV)
    yg = torch.as_tensor(y[fit_rows], dtype=torch.float32, device=DEV)
    best, best_ep, best_state = -1.0, epochs, None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.as_tensor(rng.permutation(len(fit_rows)), device=DEV)
        for i in range(0, len(fit_rows), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(net(Xg[b]), yg[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
        if holdout:
            a = roc_auc_score(y[ho_rows], predict(net, seq_arr, ho_rows))
            if a > best:
                best, best_ep = a, ep
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if holdout:
        net.load_state_dict(best_state)
    del Xg, yg, opt, sched
    torch.cuda.empty_cache()
    return net, best_ep


if __name__ == "__main__":
    t0 = time.time()
    train, test, y = load()
    n, nt = len(train), len(test)
    full = pd.concat([train, test], ignore_index=True)
    SEQ, V, L = build_seq(full)
    print(f"{NAME}: L={L}, V={V}, bf16 batch={BATCH}", flush=True)

    std = lambda z: (z - z.mean()) / (z.std() + 1e-12)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))
    oof = np.zeros(n); test_z = np.zeros(nt); eps = []
    TEST = np.arange(n, n + nt)

    for k, (tr, va) in enumerate(folds):
        ckpt = os.path.join(OOF_DIR, f"{NAME}_f{k}.npz")
        if os.path.exists(ckpt):
            z = np.load(ckpt)
            oof[va] = z["zv"]; test_z += z["zt"] / 5.0; eps.extend(z["eps"].tolist())
            print(f"  fold {k + 1} (cached): AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
            continue
        zv = np.zeros(len(va)); zt = np.zeros(nt); feps = []
        for s in SEEDS:
            net, ep = fit_fold(SEQ, y, tr, V, L, s)
            feps.append(ep)
            pv, pt = predict(net, SEQ, va), predict(net, SEQ, TEST)
            zv += std(pv) / len(SEEDS); zt += std(pt) / len(SEEDS)
            del net; gc.collect(); torch.cuda.empty_cache()
            print(f"  fold {k + 1} seed {s}: AUC {roc_auc_score(y[va], pv):.5f} (best ep {ep}) [{time.time() - t0:.0f}s]", flush=True)
        oof[va] = zv; test_z += zt / 5.0; eps.extend(feps)
        np.savez(ckpt, zv=zv, zt=zt, eps=np.array(feps))
        print(f"  fold {k + 1}: AUC {roc_auc_score(y[va], zv):.5f}", flush=True)

    fa = [roc_auc_score(y[va], oof[va]) for _, va in folds]
    auc = roc_auc_score(y, oof)
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    print(f"{NAME}: CV AUC {auc:.5f} | folds {np.round(fa, 5)} | eps {eps} | {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(OOF_DIR, f"{NAME}_oof.npy"), sig(oof))
    np.save(os.path.join(OOF_DIR, f"{NAME}_test.npy"), sig(test_z))

    ne = int(round(np.mean(eps)))
    ft_parts = []
    for s in SEEDS:
        net, _ = fit_fold(SEQ, y, np.arange(n), V, L, s, epochs=ne, holdout=False)
        ft_parts.append(std(predict(net, SEQ, TEST)))
        del net; gc.collect(); torch.cuda.empty_cache()
    final_test = sig(np.mean(ft_parts, axis=0))
    np.save(os.path.join(OOF_DIR, f"{NAME}_full.npy"), final_test)

    ids = pd.read_csv(os.path.join(DATA, "test.csv"), usecols=["id"])["id"]
    pd.DataFrame({"id": ids, TARGET: final_test}).to_csv(os.path.join(SUB_DIR, f"{NAME}.csv"), index=False)
    log_result(NAME, auc, np.std(fa), time.time() - t0, f"NO-TE Conv1d + 2L 4-head Self-Attention over 70 slots (bf16), 2 seeds, full refit {ne}ep")
    print("done", flush=True)
