"""v37 - Label-first SmolLM2-135M generative classifier, compact-vocabulary version for Kaggle 2x T4.
Standalone: runs unchanged locally or on Kaggle.

Why HuggingFaceTB/SmolLM2-135M:
  - Modern Llama architecture (RoPE, SwiGLU, GQA, RMSNorm) — distinct model family from GPT-2 (learned abs pos + GELU).
  - Byte-level BPE tokenizer splits digits individually (0..9), naturally exposing synthetic digit patterns.
  - ~135M params with 4 epochs + 4 column orders fits safely inside Kaggle's 12h 2x T4 commit limit (~9-10h).

Usage on Kaggle (2x T4, Internet ON):
  python kaggle_v37_smollm2.py bench   [--steps 150]
  python kaggle_v37_smollm2.py kaggle  [--epochs 4 --orders 4 --batch 128]
  python kaggle_v37_smollm2.py collect [--out DIR]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd


def _default_data_dir():
    if os.path.isdir("/kaggle/input"):
        hit = next(Path("/kaggle/input").rglob("train.csv"), None)
        if hit is not None:
            return str(hit.parent)
    return "data"


P = argparse.ArgumentParser()
P.add_argument("mode", choices=["bench", "folds", "kaggle", "collect"])
P.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
P.add_argument("--data", default=_default_data_dir())
P.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "parts_v37")
P.add_argument("--folds", default="0,1,2,3,4")
P.add_argument("--epochs", type=int, default=3)
P.add_argument("--orders", type=int, default=4)
P.add_argument("--batch", type=int, default=64)
P.add_argument("--grad_accum", type=int, default=2)
P.add_argument("--lr", type=float, default=3e-4)
P.add_argument("--steps", type=int, default=100)
A = P.parse_args()
os.makedirs(A.out, exist_ok=True)

FEATS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
         "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week",
         "merchant_risk_score", "prior_disputes", "merchant_category", "card_type", "auth_method", "channel",
         "device_type", "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
DEC = {"amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd", "velocity_score", "merchant_risk_score"}
NC = len(FEATS)
train = pd.read_csv(os.path.join(A.data, "train.csv"))
test = pd.read_csv(os.path.join(A.data, "test.csv"))
y = train["is_fraud"].astype(int).to_numpy()
n, nt = len(train), len(test)


def folds5():
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y))


if A.mode == "kaggle":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(A.model)
    AutoModelForCausalLM.from_pretrained(A.model)
    fs = [x.strip() for x in A.folds.split(",") if x.strip()]
    plan = [(0, ",".join(fs[0::2])), (1, ",".join(fs[1::2]))] if torch.cuda.device_count() >= 2 and len(fs) > 1 else [(0, A.folds)]
    procs = []
    for gpu, fl in plan:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        cmd = [sys.executable, __file__, "folds", "--model", A.model, "--folds", fl,
               "--epochs", str(A.epochs), "--orders", str(A.orders),
               "--batch", str(A.batch), "--grad_accum", str(A.grad_accum),
               "--lr", str(A.lr), "--data", A.data, "--out", A.out]
        procs.append(subprocess.Popen(cmd, env=env))
    sys.exit(max(p.wait() for p in procs))

if A.mode == "collect":
    from sklearn.metrics import roc_auc_score
    oof = np.zeros(n); tz = np.zeros(nt)
    for k, (_, va) in enumerate(folds5()):
        v = np.load(os.path.join(A.out, f"v37_f{k}_val.npy")); t = np.load(os.path.join(A.out, f"v37_f{k}_test.npy"))
        mu, sd = t.mean(), t.std()
        oof[va] = (v - mu) / sd; tz += (t - mu) / sd / 5
    sig = lambda z: 1 / (1 + np.exp(-z))
    print("v37_smollm2 CV AUC", round(roc_auc_score(y, oof), 5), [round(roc_auc_score(y[va], oof[va]), 5) for _, va in folds5()])
    np.save(os.path.join(A.out, "v37_smollm2_oof.npy"), sig(oof))
    np.save(os.path.join(A.out, "v37_smollm2_test.npy"), sig(tz))
    sys.exit(0)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.special import logsumexp  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
DEV = "cuda"
AMP = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

# ---------------- pre-tokenise every field once ----------------
both = pd.concat([train[FEATS], test[FEATS]], ignore_index=True)
tok = AutoTokenizer.from_pretrained(A.model)
tok.add_special_tokens({"additional_special_tokens": ["<Y0>", "<Y1>"] + [f"<C{j}>" for j in range(NC)]})
frag = []
for j, c in enumerate(FEATS):
    s = pd.Series([repr(float(v)) for v in both[c].to_numpy()]) if c in DEC else both[c].astype(str)
    codes, uniq = pd.factorize(s, sort=False)
    seqs = [[tok.convert_tokens_to_ids(f"<C{j}>")] + tok.encode(" " + str(u), add_special_tokens=False) for u in uniq]
    frag.append((codes, seqs))
Y0, Y1, EOS = tok.convert_tokens_to_ids("<Y0>"), tok.convert_tokens_to_ids("<Y1>"), tok.eos_token_id
used = sorted({t for _, seqs in frag for q in seqs for t in q} | {Y0, Y1, EOS})
remap = {t: i for i, t in enumerate(used)}
V = len(used)
MAX_F = max(len(q) for _, seqs in frag for q in seqs)
FT = np.full((len(both), NC, MAX_F), -1, dtype=np.int16)
for j, (codes, seqs) in enumerate(frag):
    arr = np.full((len(seqs), MAX_F), -1, dtype=np.int16)
    for i, q in enumerate(seqs):
        arr[i, :len(q)] = [remap[t] for t in q]
    FT[:, j, :] = arr[codes]
ROW_LEN = (FT >= 0).sum(axis=(1, 2))
y0, y1, eos = remap[Y0], remap[Y1], remap[EOS]
FT_G = torch.as_tensor(FT, device=DEV)
LEN_G = torch.as_tensor(ROW_LEN, device=DEV)
print(f"model={A.model} compact vocab V={V} (from {len(tok)}), MAX_F={MAX_F}, body tokens/row mean {ROW_LEN.mean():.1f} max {ROW_LEN.max()}", flush=True)


def pack(rows_g, labels_g, perms_g):
    B = rows_g.shape[0]
    flat = FT_G[rows_g[:, None], perms_g].reshape(B, -1).long()
    order = (flat < 0).to(torch.int8).argsort(dim=1, stable=True)
    body_len = int(LEN_G[rows_g].max())
    body = flat.gather(1, order)[:, :body_len]
    lab = torch.where(labels_g == 1, y1, y0)[:, None]
    ids = torch.cat([lab, body, torch.full((B, 1), eos, device=DEV)], 1)
    L = ids.shape[1]
    lens = LEN_G[rows_g] + 2
    att = (torch.arange(L, device=DEV)[None] < lens[:, None]).long()
    ids = torch.where(ids < 0, torch.full_like(ids, eos), ids)
    ids = torch.where(att.bool(), ids, torch.full_like(ids, eos))
    ids.scatter_(1, (lens - 1)[:, None], eos)
    return ids, att


def new_model():
    m = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.float32)
    m.config.use_cache = False
    m.resize_token_embeddings(len(tok))
    in_emb = m.get_input_embeddings()
    with torch.no_grad():
        E = in_emb.weight
        E[Y0] = E[tok.encode(" is fraud False", add_special_tokens=False)].mean(0)
        E[Y1] = E[tok.encode(" is fraud True", add_special_tokens=False)].mean(0)
        for j, c in enumerate(FEATS):
            E[tok.convert_tokens_to_ids(f"<C{j}>")] = E[tok.encode(" " + c.replace("_", " "), add_special_tokens=False)].mean(0)
        W = E[torch.as_tensor(used)].clone()
    emb = torch.nn.Embedding(V, W.shape[1], dtype=torch.float32); emb.weight.data.copy_(W)
    m.set_input_embeddings(emb)
    out_head = torch.nn.Linear(W.shape[1], V, bias=False)
    out_head.weight = emb.weight
    m.set_output_embeddings(out_head)
    m.config.vocab_size = V
    return m.to(DEV)


def train_model(rows, epochs, seed, max_steps=None):
    g = torch.Generator(device=DEV); g.manual_seed(seed); torch.manual_seed(seed)
    m = new_model(); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=A.lr, weight_decay=0.01)
    eff_bs = A.batch * A.grad_accum
    steps = max_steps or epochs * int(np.ceil(len(rows) / eff_bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=A.lr, total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    rows_g = torch.as_tensor(rows, device=DEV); yg = torch.as_tensor(y, device=DEV)
    use_scaler = AMP == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    t0, step, micro, ntok = time.time(), 0, 0, 0
    opt.zero_grad(set_to_none=True)
    while step < steps:
        perm = rows_g[torch.randperm(len(rows_g), device=DEV, generator=g)]
        for i in range(0, len(perm), A.batch):
            r = perm[i:i + A.batch]
            perms = torch.rand((len(r), NC), device=DEV, generator=g).argsort(1)
            ids, att = pack(r, yg[r], perms)
            labels = ids.masked_fill(att == 0, -100); labels[:, 0] = -100
            with torch.autocast("cuda", dtype=AMP):
                loss = m(input_ids=ids, attention_mask=att, labels=labels).loss / A.grad_accum
            scaler.scale(loss).backward()
            micro += 1; ntok += int(att.sum())
            if micro % A.grad_accum == 0 or (i + A.batch >= len(perm)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                sb = scaler.get_scale()
                scaler.step(opt); scaler.update()
                if not use_scaler or scaler.get_scale() >= sb:
                    sch.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 500 == 0:
                    print(f"    step {step}/{steps} loss {loss.item() * A.grad_accum:.4f} {ntok / (time.time() - t0):.0f} tok/s", flush=True)
                if step >= steps:
                    break
    del opt, sch, scaler
    torch.cuda.empty_cache()
    return m, ntok / (time.time() - t0)


@torch.inference_mode()
def score(m, rows, n_orders, bs=256, seed=2026):
    m.eval(); rng = np.random.default_rng(seed)
    ll = np.zeros((len(rows), n_orders, 2))
    for oi in range(n_orders):
        order = torch.as_tensor(rng.permutation(NC), device=DEV)
        for s0 in range(0, len(rows), bs):
            r = torch.as_tensor(rows[s0:s0 + bs], device=DEV); b = len(r)
            rr = torch.cat([r, r]); labs = torch.cat([torch.zeros(b, device=DEV, dtype=torch.long), torch.ones(b, device=DEV, dtype=torch.long)])
            ids, att = pack(rr, labs, order[None].expand(2 * b, NC))
            with torch.autocast("cuda", dtype=AMP):
                logits = m(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1]
            nll = F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")
            tot = (-(nll * att[:, 1:])).double().sum(1).cpu().numpy()
            ll[s0:s0 + b, oi, 0], ll[s0:s0 + b, oi, 1] = tot[:b], tot[b:]
    return logsumexp(ll[:, :, 1], 1) - logsumexp(ll[:, :, 0], 1), ll


if A.mode == "bench":
    tr, va = folds5()[0]
    torch.cuda.reset_peak_memory_stats()
    t = time.time(); m, tps = train_model(tr, 1, 0, max_steps=A.steps); tt = time.time() - t
    sec_epoch = tt / A.steps * np.ceil(len(tr) / (A.batch * A.grad_accum))
    t = time.time(); _ = score(m, va[:2000], 1); ts = (time.time() - t) / 2000
    print(f"V={V}  peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"train {tps:.0f} tok/s -> {sec_epoch / 60:.1f} min/epoch ({len(tr):,} rows, batch {A.batch}x{A.grad_accum})")
    print(f"score {1 / ts:.0f} rows/s per order (both labels)")
    for ep, K in [(2, 4), (4, 4)]:
        per_fold = ep * sec_epoch + K * ts * (len(va) + nt)
        print(f"  epochs {ep}, orders {K}: {per_fold / 60:.0f} min/fold, 3 folds on 1 GPU = {3 * per_fold / 3600:.1f} h")
    sys.exit(0)

if A.mode == "folds":
    from sklearn.metrics import roc_auc_score
    F5 = folds5(); TEST = np.arange(n, n + nt)
    for k in [int(x) for x in A.folds.split(",")]:
        if os.path.exists(os.path.join(A.out, f"v37_f{k}_test.npy")):
            print(f"fold {k} already done, skipping", flush=True); continue
        tr, va = F5[k]
        t0 = time.time(); m, tps = train_model(tr, A.epochs, seed=k)
        sv, llv = score(m, va, A.orders)
        np.save(os.path.join(A.out, f"v37_f{k}_val.npy"), sv)
        if k == 0:
            for K in (1, 2, 4):
                if K <= A.orders:
                    z = logsumexp(llv[:, :K, 1], 1) - logsumexp(llv[:, :K, 0], 1)
                    print(f"  fold 0 AUC with {K} orders: {roc_auc_score(y[va], z):.5f}", flush=True)
        st, _ = score(m, TEST, A.orders)
        np.save(os.path.join(A.out, f"v37_f{k}_test.npy"), st)
        print(f"fold {k}: AUC {roc_auc_score(y[va], sv):.5f}  ({tps:.0f} tok/s, {(time.time() - t0) / 60:.0f} min)", flush=True)
        del m
        torch.cuda.empty_cache()
