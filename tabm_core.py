"""TabM model, training and prediction - shared by step4_train.py and the exp_*.py experiments (one implementation).
Model: TabM (Gorishniy et al. 2025), 3 blocks x d_block, k members, piecewise-linear embeddings (NBINS bins fitted on the training
rows only, DEMB dims), dropout, class-weighted cross-entropy (w_c = N / (7 n_c)), AdamW, batch BATCH.
Epoch selection: macro-F1 averaged over the validation participants after every epoch, best epoch kept (patience PATIENCE)."""
import numpy as np, torch
from torch import nn
from sklearn.metrics import f1_score
import tabm, rtdl_num_embeddings as numemb
from config import NBINS, DEMB, DBLOCK, MEMBERS, PATIENCE, BATCH, LR, WD
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def macro_f1_people(yt, yp, subj):
    """Mean over participants of the seven-class macro-F1."""
    return np.mean([f1_score(yt[subj == s], yp[subj == s], labels=range(7), average='macro', zero_division=0) for s in np.unique(subj)])

class PlainMLP(nn.Module):
    """Baseline for the classifier comparison: the same 3 x d_block blocks (ReLU, dropout), one member, no feature embeddings.
    Output shape (batch, 1, 7) like TabM, so training and prediction code are shared."""
    def __init__(self, d_in, d_block=DBLOCK, dropout=.1):
        super().__init__(); L, d = [], d_in
        for _ in range(3): L += [nn.Linear(d, d_block), nn.ReLU(), nn.Dropout(dropout)]; d = d_block
        self.net = nn.Sequential(*L, nn.Linear(d, 7))
    def forward(self, x): return self.net(x).unsqueeze(1)

def tabm_make(Xtr, d_block=DBLOCK, dropout=.1, k=MEMBERS, plain=False):
    if plain: return PlainMLP(Xtr.shape[1], d_block, dropout).to(DEV)
    xt = torch.as_tensor(Xtr); const = (xt == xt[0]).all(0); idx = torch.where(~const)[0].tolist()
    fit = numemb.compute_bins(xt[:, idx], n_bins=NBINS) if idx else []; by = dict(zip(idx, fit))         # bins from training rows only
    bins = [by[j] if j in by else torch.stack((xt[0, j] - 1., xt[0, j] + 1.)) for j in range(Xtr.shape[1])]
    emb = numemb.PiecewiseLinearEmbeddings(bins, DEMB, activation=True, version='B')
    return tabm.TabM.make(n_num_features=Xtr.shape[1], d_out=7, n_blocks=3, num_embeddings=emb, d_block=d_block, dropout=dropout, k=k, arch_type='tabm').to(DEV)

@torch.no_grad()
def tabm_pred(m, Xe):
    """Window probabilities = mean of the k members' softmax."""
    m.eval(); return np.concatenate([m(torch.as_tensor(Xe[i:i + 1024], device=DEV)).softmax(-1).mean(1).cpu().numpy() for i in range(0, len(Xe), 1024)])

def tabm_fit(Xtr, ytr, epochs, seed, val=None, stage='', d_block=DBLOCK, dropout=.1, lr=LR, wd=WD, k=MEMBERS, plain=False):
    """Train for at most `epochs`. With val = (Xv, yv, subj_v): early stopping on validation macro-F1, returns (best model, best epoch).
    Without val: trains exactly `epochs` epochs. Returns (model, epoch count)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = tabm_make(Xtr, d_block, dropout, k, plain)
    cnt = np.bincount(ytr, minlength=7).astype(float); cw = torch.tensor(len(ytr) / (7 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd); best, state, stale, bep = -1, None, 0, 0
    Xt = torch.as_tensor(Xtr, device=DEV); yt = torch.as_tensor(ytr, device=DEV)
    for ep in range(1, epochs + 1):
        m.train(); order = torch.as_tensor(rng.permutation(len(ytr)), device=DEV)
        for s in range(0, len(ytr), BATCH):
            b = order[s:s + BATCH]; lo = m(Xt[b]); l = nn.functional.cross_entropy(lo.flatten(0, 1), yt[b].repeat_interleave(lo.shape[1]), weight=cw)
            opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        print(f'\r    {stage}: epoch {ep}/{epochs}      ', end='', flush=True)
        if val is not None:
            Xv, yv, sv = val; sc = macro_f1_people(yv, tabm_pred(m, Xv).argmax(1), sv)
            if sc > best: best, bep, stale, state = sc, ep, 0, {kk: v.detach().clone() for kk, v in m.state_dict().items()}
            else: stale += 1
            if stale >= PATIENCE: break
    if state is not None: m.load_state_dict(state)
    m.val_score = best                                   # best validation macro-F1 (-1 without validation)
    print(flush=True); return m, (max(bep, 1) if val is not None else epochs)

def select_and_retrain(X, Y, SUB, tr, va, src, te, seed_sel, seed_fin, epochs, stage='', **hp):
    """The paper's recipe for one fold: choose the epoch count on the validation rows, retrain from scratch on train + validation
    for that many epochs, predict the test rows once. Returns (window probabilities of te, epoch count)."""
    _, ep = tabm_fit(X[tr], Y[tr], epochs, seed_sel, (X[va], Y[va], SUB[va]), stage=f'{stage} step 1', **hp)
    m, _ = tabm_fit(X[src], Y[src], ep, seed_fin, stage=f'{stage} step 2 ({ep} ep)', **hp)
    return tabm_pred(m, X[te]), ep
