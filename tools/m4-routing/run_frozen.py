"""Run a frozen step-1 simulator binary exactly as wave.py run_locked() does. argv: runtime preset run_dir db"""
import os, subprocess, sys
rt, preset, folder, db = sys.argv[1:5]
sys.path.insert(0, rt)
from launcher.exec import _build_subprocess_env
env = _build_subprocess_env()
env["PYTHONPATH"] = rt + os.pathsep + env.get("PYTHONPATH", "")
env.update(SERVINGSTUDIO_NO_GPU="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
           TOKIO_WORKER_THREADS="1", VIBESIM_PROFILE_DB=db, M4_CHUNK_OBSERVATIONS=os.path.join(folder, "chunks.csv"))
os.makedirs(folder, exist_ok=True)
with open(os.path.join(folder, "stdout.log"), "w") as f:
    rc = subprocess.run([rt + "/target/release/simulator", "run", preset, "--error-json", folder + "/error.json"],
                        cwd=rt, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
open(os.path.join(folder, "success" if rc == 0 else "failure"), "w").write(str(rc))
print(folder, rc)
