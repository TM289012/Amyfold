"""How much of the fitted model's agreement with FoldX survives controlling
for residue composition?

Per structure, under leave-one-protein-family-out:
   rho(model, FoldX)                     the headline 0.752
   partial rho(model, FoldX | identity)  what survives the composition control
   rho(model, identity)                  how much the model is just reproducing
                                         a lookup table

    AMYFOLD_STRUCTURES=... python3 fitted_partial.py
"""
import os, sys, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'amyfold')); sys.path.insert(0, HERE)
from amyfold import parse_pdb, compute_features, expand   # noqa
from fam import family                                    # noqa
SEARCH = [d for d in [HERE, os.environ.get('AMYFOLD_STRUCTURES'),
                      '/sessions/adoring-vigilant-fermat/mnt/outputs'] if d]
LAM = 50.0

def _avg_rank(x):
    """Ranks with tied values averaged, the standard Spearman convention.

    Replaces _avg_rank(x), which assigns distinct ranks to tied
    values and therefore depends on the order of the input rows.
    """
    import numpy as _np
    x = _np.asarray(x, float)
    o = _np.argsort(x, kind="mergesort")
    r = _np.empty(len(x), float)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0: return np.nan
    ra = _avg_rank(a); rb = _avg_rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))

def partial(a, b, c):
    rab, rac, rbc = sp(a, b), sp(a, c), sp(b, c)
    d = np.sqrt((1 - rac**2) * (1 - rbc**2))
    return np.nan if d == 0 or d != d else (rab - rac*rbc)/d

def ridge(X, y, lam=LAM):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam*np.eye(Xb.shape[1]); A[-1, -1] -= lam
    return np.linalg.solve(A, Xb.T @ y)

def fx_of(path):
    fx = {}
    with open(path, errors='ignore') as fh:
        for ln in fh:
            if ln.startswith('ATOM'):
                try: fx.setdefault((ln[21], int(ln[22:26])), float(ln[60:66]))
                except (ValueError, IndexError): pass
    return fx

atlas = {}
for base in SEARCH:
    p = os.path.join(base, 'atlas.json')
    if os.path.exists(p): atlas = json.load(open(p)); break
found = {}
for base in SEARCH:
    for p in glob.glob(os.path.join(base, '*-residue.pdb')):
        found.setdefault(os.path.basename(p).replace('-residue.pdb', ''), p)

data = []
for pdb, path in found.items():
    try:
        res = parse_pdb(path); pos, aa, Xb = compute_features(res); fx = fx_of(path)
    except Exception: continue
    keys = list(res.keys())
    y = (np.array([fx.get(keys[i], np.nan) for i in range(len(pos))])
         if len(keys) == len(pos) else None)
    if y is None or np.isnan(y).any():
        first = sorted({k[0] for k in fx})[0]
        y = np.array([fx.get((first, p), np.nan) for p in pos])
    ok = ~np.isnan(y)
    if ok.sum() < 15 or np.nanstd(y[ok]) < 1e-9: continue
    f = family(atlas.get(pdb, {}).get('prot', ''))
    if f == 'other': f = f'other:{pdb}'
    data.append(dict(pdb=pdb, fam=f, aa=np.asarray(aa)[ok],
                     X=expand(Xb[ok]), y=y[ok]))

fams = sorted({d['fam'] for d in data})
raw, par, mi = [], [], []
for f in fams:
    tr = [d for d in data if d['fam'] != f]; te = [d for d in data if d['fam'] == f]
    s, c = {}, {}
    for d in tr:
        for a, v in zip(d['aa'], d['y']): s[a] = s.get(a, 0.)+v; c[a] = c.get(a, 0)+1
    lut = {a: s[a]/c[a] for a in s if c[a] >= 3}
    g = float(np.mean([d['y'].mean() for d in tr]))
    w = ridge(np.vstack([d['X'] for d in tr]), np.concatenate([d['y'] for d in tr]))
    for d in te:
        pred = np.hstack([d['X'], np.ones((len(d['X']), 1))]) @ w
        ident = np.array([lut.get(a, g) for a in d['aa']])
        r, q, m = sp(pred, d['y']), partial(pred, d['y'], ident), sp(pred, ident)
        if r == r and q == q: raw.append(abs(r)); par.append(abs(q)); mi.append(abs(m))

raw, par, mi = np.array(raw), np.array(par), np.array(mi)
def ci(v, n=10000, seed=37):
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

print(f'{len(raw)} structures, leave-one-protein-family-out\n')
for lab, v in (('rho(fitted model, FoldX)', raw),
               ('   partial, controlling identity', par),
               ('rho(fitted model, identity lookup)', mi)):
    lo, hi = ci(v)
    print(f'{lab:<36}{v.mean():>7.3f}   [{lo:.3f}, {hi:.3f}]')
print(f'\nagreement with FoldX surviving the composition control: '
      f'{100*par.mean()/raw.mean():.0f}%')
print(f'the fitted model reproduces the identity lookup at {mi.mean():.3f}')
