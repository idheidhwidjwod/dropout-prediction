"""RQ1: GRU over the view sequence of a sitting, per-step hazard output. Same folds and temporal split as 10_models."""
import sys, os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
torch.set_num_threads(4)
TAG = os.environ.get('TAG', ''); TARGET = os.environ.get('TARGET', 'end')
d = load(TAG)
if TARGET != 'end':
    d = d[d.etype != 'censored'].reset_index(drop=True)
    want = {'abandon': 'abandoned', 'pause': 'paused', 'complete': 'completed'}[TARGET]
    d['end'] = ((d.end == 1) & (d.etype == want)).astype(int)
X, _ = design(d); y = d.end.values.astype(np.float32)
sit_codes, sit_idx = np.unique(d.sitting.values, return_inverse=True)
rows_by_sit = pd.Series(np.arange(len(d))).groupby(sit_idx).apply(list).to_dict()  # rows are time ordered within sitting

class Net(nn.Module):
    def __init__(s, p, h=32):
        super().__init__(); s.inp = nn.Linear(p, h); s.gru = nn.GRU(h, h, batch_first=True); s.out = nn.Linear(h, 1)
    def forward(s, x):
        z, _ = s.gru(torch.relu(s.inp(x))); return s.out(z).squeeze(-1)

def batches(sits, Xs, bs=64, shuffle=False, rng=None):
    sits = list(sits)
    if shuffle: rng.shuffle(sits)
    for i in range(0, len(sits), bs):
        b = sits[i:i + bs]; L = max(len(rows_by_sit[s]) for s in b)
        xb = np.zeros((len(b), L, Xs.shape[1]), np.float32); yb = np.zeros((len(b), L), np.float32); mb = np.zeros((len(b), L), np.float32)
        for j, s in enumerate(b):
            r = rows_by_sit[s]; xb[j, :len(r)] = Xs[r]; yb[j, :len(r)] = y[r]; mb[j, :len(r)] = 1
        yield b, torch.tensor(xb), torch.tensor(yb), torch.tensor(mb)

def fit_predict(tr, te, seeds=(1, 2, 3)):
    sc = StandardScaler().fit(X.iloc[tr]); Xs = np.nan_to_num(sc.transform(X).astype(np.float32))
    tr_s = np.unique(sit_idx[tr]); te_s = np.unique(sit_idx[te])
    grp = d.learner_id.values[[rows_by_sit[s][0] for s in tr_s]]
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(tr_s, groups=grp))
    fit_s, val_s = tr_s[a], tr_s[b]
    preds = np.zeros(len(d)); bce = nn.BCEWithLogitsLoss(reduction='none')
    for seed in seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = Net(Xs.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        best, best_state, bad = 1e9, None, 0
        for ep in range(60):
            net.train()
            for _, xb, yb, mb in batches(fit_s, Xs, shuffle=True, rng=rng):
                opt.zero_grad(); l = (bce(net(xb), yb) * mb).sum() / mb.sum(); l.backward(); opt.step()
            net.eval(); tot = n = 0
            with torch.no_grad():
                for _, xb, yb, mb in batches(val_s, Xs):
                    tot += float((bce(net(xb), yb) * mb).sum()); n += float(mb.sum())
            if tot / n < best - 1e-4: best, best_state, bad = tot / n, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 6: break
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            for b, xb, _, _ in batches(te_s, Xs, bs=256):
                p = torch.sigmoid(net(xb)).numpy()
                for j, s in enumerate(b):
                    r = rows_by_sit[s]; preds[r] += p[j, :len(r)] / len(seeds)
    return preds[te]

out = pd.read_csv(os.path.join(DATA, f'pred_cv_{TARGET}_{MODE}{TAG}.csv.gz'))
assert (out.y.values == y).all()
p = np.full(len(d), np.nan); t = time.time()
for i, (tr, te) in enumerate(folds(d)):
    p[te] = fit_predict(tr, te); print('fold', i, round(time.time() - t), flush=True)
out['M5'] = p; out.to_csv(os.path.join(DATA, f'pred_cv_{TARGET}_{MODE}{TAG}.csv.gz'), index=False)
print('M5 cv', round(auc(y, p), 3))
if TARGET == 'end' and not TAG:
    tr, te, cut = temporal_split(d)
    tout = pd.read_csv(os.path.join(DATA, f'pred_temporal_end_{MODE}.csv.gz'))
    tout['M5'] = fit_predict(tr, te); tout.to_csv(os.path.join(DATA, f'pred_temporal_end_{MODE}.csv.gz'), index=False)
    print('M5 temporal', round(auc(tout.y, tout.M5), 3))
