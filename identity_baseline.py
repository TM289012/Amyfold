"""How much of FoldX per-residue dG is amino-acid identity alone?

Runs inside the same data-loading harness as verify_amyfold.py, so every
predictor below is scored on identical structures and identical positions.

Predictors, all under LEAVE-ONE-PROTEIN-FAMILY-OUT:
    identity lookup   mean FoldX dG per residue TYPE, fitted on the other
                      families. No coordinates, no contacts, no burial.
    hydropathy        Kyte-Doolittle value of the residue. No structure.
    burial alone      the weighted contact number, feature 4. Structure, no
                      chemistry.
    fitted model      13 features expanded to 104, ridge lam=50. Full model.

Also: the polymorph test. For every protein with two or more annotated
structures, the FoldX per-residue profile of one polymorph against another over
shared residue numbers. If the target is identity-dominated these must agree
almost perfectly, because polymorphs of one protein have identical sequence.

    AMYFOLD_STRUCTURES=/path/to/structures python3 identity_baseline.py
"""
import os, sys, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'amyfold'))
sys.path.insert(0, HERE)
from amyfold import parse_pdb, compute_features, expand            # noqa
from fam import family                                             # noqa

SEARCH = [d for d in [HERE, os.path.join(HERE, 'structures'),
                      os.environ.get('AMYFOLD_STRUCTURES'),
                      '/sessions/adoring-vigilant-fermat/mnt/outputs'] if d]

KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
      'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
      'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
      'Y': -1.3, 'V': 4.2}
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


def find_structures():
    out = {}
    for base in SEARCH:
        for p in glob.glob(os.path.join(base, '*-residue.pdb')):
            out.setdefault(os.path.basename(p).replace('-residue.pdb', ''), p)
    return out


def foldx_from_bfactor(path):
    fx = {}
    with open(path, errors='ignore') as fh:
        for ln in fh:
            if ln.startswith('ATOM'):
                try:
                    fx.setdefault((ln[21], int(ln[22:26])), float(ln[60:66]))
                except (ValueError, IndexError):
                    pass
    return fx


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    ra = _avg_rank(a)
    rb = _avg_rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def ridge(X, y, lam=LAM):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, Xb.T @ y)


def boot_ci(v, n=10000, seed=37):
    v = np.asarray([x for x in v if x == x])
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


# --------------------------------------------------------------- load
atlas = {}
for base in SEARCH:
    p = os.path.join(base, 'atlas.json')
    if os.path.exists(p):
        atlas = json.load(open(p)); break

data = []
for pdb, path in find_structures().items():
    try:
        res = parse_pdb(path)
        pos, aa, Xb = compute_features(res)
        fx = foldx_from_bfactor(path)
    except Exception:
        continue
    keys = list(res.keys())
    y = (np.array([fx.get(keys[i], np.nan) for i in range(len(pos))])
         if len(keys) == len(pos) else None)
    if y is None or np.isnan(y).any():
        first = sorted({k[0] for k in fx})[0]
        y = np.array([fx.get((first, p), np.nan) for p in pos])
    ok = ~np.isnan(y)
    if ok.sum() < 15 or np.nanstd(y[ok]) < 1e-9:
        continue
    prot = atlas.get(pdb, {}).get('prot', '')
    f = family(prot)
    if f == 'other':
        f = f'other:{pdb}'
    data.append(dict(pdb=pdb, fam=f, prot=prot,
                     aa=np.asarray(aa)[ok], pos=np.asarray(pos)[ok],
                     Xr=Xb[ok], X=expand(Xb[ok]), y=y[ok], n=int(ok.sum())))

fams = sorted({d['fam'] for d in data})
print(f'structures {len(data)}   families {len(fams)}')
print()

# ------------------------------------------------- leave-one-family-out
res = {k: [] for k in ('identity', 'hydropathy', 'burial', 'fitted')}
for f in fams:
    tr = [d for d in data if d['fam'] != f]
    te = [d for d in data if d['fam'] == f]

    lut, cnt = {}, {}
    for d in tr:
        for a, v in zip(d['aa'], d['y']):
            lut[a] = lut.get(a, 0.0) + v
            cnt[a] = cnt.get(a, 0) + 1
    lut = {a: lut[a] / cnt[a] for a in lut if cnt[a] >= 3}
    gmean = float(np.mean([d['y'].mean() for d in tr]))

    w = ridge(np.vstack([d['X'] for d in tr]),
              np.concatenate([d['y'] for d in tr]))

    for d in te:
        res['identity'].append(spearman([lut.get(a, gmean) for a in d['aa']], d['y']))
        res['hydropathy'].append(spearman([KD.get(a, 0.0) for a in d['aa']], d['y']))
        res['burial'].append(spearman(d['Xr'][:, 4], d['y']))
        res['fitted'].append(spearman(
            np.hstack([d['X'], np.ones((len(d['X']), 1))]) @ w, d['y']))

print('LEAVE-ONE-PROTEIN-FAMILY-OUT, all 62 structures, identical positions')
print(f'{"predictor":<30}{"mean |rho|":>11}{"95% CI":>20}{"median":>9}{"pos":>8}')
order = ['burial', 'hydropathy', 'identity', 'fitted']
label = {'burial': 'burial alone (no chemistry)',
         'hydropathy': 'Kyte-Doolittle (no structure)',
         'identity': 'identity lookup (no structure)',
         'fitted': 'fitted model, 104 terms'}
for k in order:
    v = np.array([abs(x) for x in res[k] if x == x])
    lo, hi = boot_ci(v)
    print(f'{label[k]:<30}{v.mean():>11.3f}   [{lo:.3f}, {hi:.3f}]'
          f'{np.median(v):>9.3f}{len(v):>8}')

ident = np.array([abs(x) for x in res['identity'] if x == x])
fit = np.array([abs(x) for x in res['fitted'] if x == x])
print()
print(f'structure contributed by the full model over a 20-number lookup table:'
      f'  {fit.mean() - ident.mean():+.3f}')
pair = [(abs(a), abs(b)) for a, b in zip(res['identity'], res['fitted'])
        if a == a and b == b]
d = np.array([b - a for a, b in pair])
rng = np.random.default_rng(37)
md = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
print(f'  paired difference 95% CI [{np.percentile(md,2.5):+.3f}, '
      f'{np.percentile(md,97.5):+.3f}]   fitted better on '
      f'{sum(1 for a,b in pair if b>a)} of {len(pair)}')

# ------------------------------------------------------- polymorph test
print()
print('POLYMORPH TEST: FoldX profile of one polymorph against another')
print('(identical sequence, different fold. Identity-dominated target => ~1.0)')
byfam = {}
for d in data:
    if not d['fam'].startswith('other:'):
        byfam.setdefault(d['fam'], []).append(d)
rows = []
for f, ds in sorted(byfam.items()):
    if len(ds) < 2:
        continue
    vals = []
    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            a, b = ds[i], ds[j]
            ma = {int(p): v for p, v in zip(a['pos'], a['y'])}
            mb = {int(p): v for p, v in zip(b['pos'], b['y'])}
            sh = sorted(set(ma) & set(mb))
            if len(sh) >= 15:
                r = spearman([ma[p] for p in sh], [mb[p] for p in sh])
                if r == r:
                    vals.append(r)
    if vals:
        rows.append((f, len(ds), len(vals), float(np.mean(vals))))
print(f'{"family":<12}{"structures":>11}{"pairs":>7}{"mean rho between polymorphs":>30}')
for f, ns, npair, m in sorted(rows, key=lambda r: -r[2]):
    print(f'{f:<12}{ns:>11}{npair:>7}{m:>30.3f}')
if rows:
    allm = np.average([r[3] for r in rows], weights=[r[2] for r in rows])
    print(f'\npair-weighted mean across {sum(r[2] for r in rows)} polymorph pairs '
          f'in {len(rows)} proteins: {allm:.3f}')
