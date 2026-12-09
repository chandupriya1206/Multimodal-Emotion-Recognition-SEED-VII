"""Zip the whole MDPI journal work (code, run scripts, README, results, figures, logs, predictions, extras, draft).
Leaves out only what is rebuilt from the raw data or is too large: outputs/cache (features, ~450 MB) and __pycache__.
Run:  python extras\\make_zip.py [--with-cache]   -> C:\\SEED VII\\SEED7_journal_MDPI.zip"""
import os, sys, zipfile, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'SEED7_journal_MDPI.zip'); CACHE = '--with-cache' in sys.argv
def skip(rel):
    r = rel.replace('\\', '/')
    if '__pycache__' in r or r.endswith(('.lock', '.tmp.npz', '.pyc')): return True
    return (not CACHE) and r.startswith('outputs/cache/') and not r.endswith('.json')
n = b = 0; t0 = time.time()
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for d, _, fs in os.walk(HERE):
        for f in fs:
            full = os.path.join(d, f); rel = os.path.relpath(full, HERE)
            if skip(rel): continue
            z.write(full, os.path.join('SEED7_public', rel)); n += 1; b += os.path.getsize(full)
    z.writestr('SEED7_public/ZIP_CONTENTS.txt', 'MDPI Electronics journal work: SEED-VII cross-subject seven-emotion recognition (EEG + eye).\n'
               'Code: step0-step5 (pipeline), exp_*.py (extra experiments), fig*/analysis*.py (figures and tables), *.bat (how to run).\n'
               'outputs/results: all reports (.md). outputs/figures: figures. outputs/predictions: saved predictions of every run.\n'
               'extras: draft manuscript, SD tables, ICA recall analysis, this zip script.\n'
               + ('' if CACHE else 'Not included: outputs/cache (feature files, rebuilt by step0-step3 from the raw data). Raw EEG/eye data are not included.\n'))
print(f'{OUT}\n{n} files, {b / 1e6:.0f} MB before compression, {os.path.getsize(OUT) / 1e6:.0f} MB zipped, {time.time() - t0:.0f} s')
