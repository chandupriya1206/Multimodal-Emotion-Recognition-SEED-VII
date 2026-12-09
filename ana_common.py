"""Shared helpers for the analysis scripts (fig*.py, table*.py, analysis_*.py): no training, only the saved predictions and features.
Predictions: <OUT>/predictions/<protocol>_<input>_tXX.npz from step4 (protocol loso or unseen; input eeg_eye, eeg, eye)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import *
from exp_common import load_index, load_pred, late

EMO_SHORT = ['Hap', 'Sur', 'Neu', 'Sad', 'Dis', 'Fea', 'Ang']
EC = ['#E69F00', '#CC79A7', '#8C8C8C', '#0072B2', '#009E73', '#56B4E9', '#D55E00']           # one colour per emotion (Okabe-Ito based)
MC = dict(eeg='#0072B2', eye='#E69F00', early='#6B6B6B', late='#C8102E')                     # one colour per model
NEG = [3, 4, 5, 6]

def style(size=8.5):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': size, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .8, 'axes.edgecolor': '#444', 'savefig.dpi': 600, 'legend.frameon': False})

def save(fig, name):
    fig.savefig(os.path.join(FIGS, name), bbox_inches='tight'); plt.close(fig); print('->', os.path.join(FIGS, name))

def write(name, lines):
    p = os.path.join(RES, name); open(p, 'w', encoding='utf-8').write('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('->', p)

def model_preds(proto='loso', pred_dir=PRED, pattern='{proto}_{inp}_t{t:02d}.npz', names=None):
    """Per participant (list of 20): dict eeg / eye / early / late -> (test rows, window probabilities), rows sorted.
    names maps eeg / eye / early to the input names used in the file pattern (default: step4 names)."""
    names = names or dict(eeg='eeg', eye='eye', early='eeg_eye'); out = []
    for t in SUBJECTS:
        o = {k: load_pred(os.path.join(pred_dir, pattern.format(proto=proto, inp=n, t=t))) for k, n in names.items()}
        te = o['early'][0]
        for k in o: assert np.array_equal(o[k][0], te), f'participant {t}: models scored different windows'
        o['late'] = (te, late(o['early'][1], o['eeg'][1], o['eye'][1])); out.append(o)
    return out

def acc(lst, k, Y):
    return np.array([(o[k][1].argmax(1) == Y[o[k][0]]).mean() * 100 for o in lst])

def tci(x):
    from scipy import stats
    x = np.asarray(x); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), h
