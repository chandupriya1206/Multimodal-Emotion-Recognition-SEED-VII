"""Used by run_all.bat and run_experiments.bat (argument exp: only waits): waits until no live training worker holds a lock, then exits 0 if all 60 prediction files of the
protocol exist, 1 otherwise (so a failed fold stops the pipeline instead of producing a 19-participant report)."""
import os, sys, glob, time, psutil
from config import PRED, INPUTS, SUBJECTS
proto = sys.argv[1]
def live(lk):
    try: return psutil.pid_exists(int(open(lk).read().split()[0]))
    except Exception: return time.time() - os.path.getmtime(lk) < 60
locks = lambda: glob.glob(os.path.join(PRED, '*.lock')) + glob.glob(os.path.join(PRED, 'exp', '*', '*.lock'))
while any(live(l) for l in locks()): print('waiting for the other workers...', flush=True); time.sleep(60)
if proto == 'exp': print('no worker running'); sys.exit(0)        # run_experiments.bat: the script itself is run once more to finish
missing = [f'{proto}_{i}_t{t:02d}' for i in INPUTS for t in SUBJECTS if not os.path.exists(os.path.join(PRED, f'{proto}_{i}_t{t:02d}.npz'))]
if missing: print(f'ERROR: {len(missing)} {proto} predictions missing, e.g. {missing[:3]} - see logs/step4_errors.txt, then run again'); sys.exit(1)
print(f'{proto}: all 60 prediction files present')
