"""Sequential offline GPU-only runner: executes v45 -> v46 -> v47 strictly one at a time."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "v45_xgb_raw_pl10_gpu.py",
    "v46_ftt_plr.py",
    "v47_stack.py",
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
print(f"\nALL OFFLINE GPU RUNS COMPLETE in {(time.time() - t0) / 60:.1f} min", flush=True)
