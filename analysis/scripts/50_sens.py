"""Sensitivity: sitting gap 10 / 60 minutes (display-time models), 7-day follow-up for end types."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
res = {}
for t in ('', '_g10', '_g60'):
    p = pd.read_csv(os.path.join(DATA, f'pred_cv_end_display{t}.csv.gz'))
    b = json.load(open(os.path.join(OUTD, f'build{t}.json')))
    res[t or '_g30'] = {'n_sittings': b['n_sittings'], 'base': float(p.y.mean()),
                        **{m: float(auc(p.y, p[m])) for m in ('M0', 'M1', 'M2', 'M3', 'M4')}}
b7 = json.load(open(os.path.join(OUTD, 'build_f7.json')))
res['_f7_etype'] = b7['etype_counts']
json.dump(res, open(os.path.join(OUTD, 'sensitivity.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
