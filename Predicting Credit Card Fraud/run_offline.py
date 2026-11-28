"""Sequential offline runner: executes v40 -> v41 -> v42 -> v43 -> v44 strictly one at a time."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "v40_r2_pl10_xgb_gpu.py",
    "v41_r2_pl10_lgb_tree73.py",
    "v42_digit_attn.py",
    "v43_modern_nca.py",
    "v44_stack.py",
]

t0 = time.time()
for s in SCRIPTS:
    p = os.path.join(HERE, s)
    print(f"\n=== [{time.time() - t0:.0f}s] STARTING {s} ===", flush=True)
    rc = subprocess.run([sys.executable, p], cwd=HERE).returncode
    print(f"=== [{time.time() - t0:.0f}s] FINISHED {s} (rc={rc}) ===", flush=True)
    if rc != 0:
        print(f"Stopping pipeline because {s} failed with rc={rc}", flush=True)
        sys.exit(rc)
print(f"\nALL OFFLINE RUNS COMPLETE in {(time.time() - t0) / 60:.1f} min", flush=True)
