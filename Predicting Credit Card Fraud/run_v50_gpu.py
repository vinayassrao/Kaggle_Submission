"""Sequential GPU runner: v50_realmlp_fp -> v51_stack strictly one at a time."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for s in ["v50_realmlp_fp.py", "v51_stack.py"]:
    p = os.path.join(HERE, s)
    print(f"\n=== [{time.time():.0f}] STARTING {s} ===", flush=True)
    rc = subprocess.run([sys.executable, p], cwd=HERE).returncode
    print(f"=== FINISHED {s} (rc={rc}) ===", flush=True)
    if rc != 0:
        sys.exit(rc)
