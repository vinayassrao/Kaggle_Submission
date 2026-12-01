# E5: score all S6E11 train/test rows with the 8-epoch replica LM (trained locally on the 20k original rows only).
import glob, hashlib, os, shutil, subprocess, sys, time
import numpy as np
W = "/kaggle/working/e5"; os.makedirs(W + "/ckpt", exist_ok=True)
f = lambda pat: sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
shutil.copy(f("e5_replica_lm.py")[0], W)
shutil.copy(f("replica_b0_l0_n0_e8.pt")[0], W + "/ckpt/")
tr = [p for p in f("train.csv") if "s6e11" in p or "playground" in p] or f("train.csv")
env = dict(os.environ, DATA_DIR=os.path.dirname(tr[0]), ORIG_CSV=f("credit_card_fraud_2026.csv")[0],
           TAG="lm_e8", REP_EPOCHS="8", K_REP="4")
print("data", env["DATA_DIR"], env["ORIG_CSV"], flush=True)
subprocess.run([sys.executable, "-c", "import e5_replica_lm as m; m.load_data()"], cwd=W, env=env, check=True)
z = np.load(W + "/cache.npz")
want = {"toks": "8b9c73920669086348d3ba14544d18b8", "vocab": "284cebcabb56cb284960926a3a874ec8", "y": "57cf60ec98bd1693a2f99ea00bf4b1da"}
for k, v in want.items():
    h = hashlib.md5(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
    print(k, h, "OK" if h == v else "MISMATCH", flush=True)
    assert h == v, f"cache {k} differs from the local build"
t0 = time.time()
ps = [subprocess.Popen([sys.executable, "e5_replica_lm.py", "replica"], cwd=W,
                       env=dict(env, CUDA_VISIBLE_DEVICES=str(g), NPART="2", PART=str(g))) for g in (0, 1)]
rc = [p.wait() for p in ps]
print("parts done", rc, f"{(time.time() - t0) / 60:.1f} min", flush=True)
assert rc == [0, 0]
subprocess.run([sys.executable, "e5_replica_lm.py", "replica"], cwd=W, env=dict(env, CUDA_VISIBLE_DEVICES="0"), check=True)
for fn in ("rep_train.npy", "rep_test.npy", "run.log"):
    shutil.copy(f"{W}/out/lm_e8/{fn}", "/kaggle/working/")
shutil.rmtree(W + "/ckpt"); os.remove(W + "/cache.npz")
print("finished", f"{(time.time() - t0) / 60:.1f} min", flush=True)
