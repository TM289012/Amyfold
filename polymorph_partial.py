"""Does composition explain the cross-polymorph invariance of FoldX profiles?

van der Kant et al. report that stabilising regions are shared across
polymorphs of one sequence, and read it as a property of amyloid architecture.
If the FoldX per-residue value is largely a function of residue identity, the
sharing follows arithmetically, because polymorphs have identical sequence.

Test: Spearman between two polymorphs' FoldX profiles over shared positions,
then the PARTIAL correlation controlling for the identity-lookup prediction at
those positions. The lookup is fitted leave-one-protein-family-out, so it never
sees the family it is applied to.

   partial -> ~0   composition explains the invariance
   partial stays   the fold contributes beyond composition
"""
import os, sys, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'amyfold')); sys.path.insert(0, HERE)
from amyfold import parse_pdb, compute_features   # noqa
from fam import family                            # noqa
SEARCH = [HERE, os.environ.get('AMYFOLD_STRUCTURES'),
          '/sessions/adoring-vigilant-fermat/mnt/outputs']
SEARCH = [d for d in SEARCH if d]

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
    """Spearman partial correlation of a,b controlling c (rank-based)."""
    rab, rac, rbc = sp(a, b), sp(a, c), sp(b, c)
    d = np.sqrt((1 - rac**2) * (1 - rbc**2))
    return np.nan if d == 0 or d != d else (rab - rac*rbc) / d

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
        found.setdefault(os.path.basename(p).replace('-residue.pdb',''), p)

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
                     pos=np.asarray(pos)[ok].astype(int), y=y[ok]))

fams = sorted({d['fam'] for d in data})
LUT = {}
for f in fams:
    s, c = {}, {}
    for d in data:
        if d['fam'] == f: continue
        for a, v in zip(d['aa'], d['y']):
            s[a] = s.get(a, 0.) + v; c[a] = c.get(a, 0) + 1
    g = float(np.mean([d['y'].mean() for d in data if d['fam'] != f]))
    LUT[f] = ({a: s[a]/c[a] for a in s if c[a] >= 3}, g)

byfam = {}
for d in data:
    if not d['fam'].startswith('other:'): byfam.setdefault(d['fam'], []).append(d)

print(f'{"family":<11}{"pairs":>6}{"raw rho":>10}{"partial":>10}{"drop":>8}')
raws, pars, wts = [], [], []
for f, ds in sorted(byfam.items()):
    if len(ds) < 2: continue
    lut, g = LUT[f]
    rr, pp = [], []
    for i in range(len(ds)):
        for j in range(i+1, len(ds)):
            a, b = ds[i], ds[j]
            ma = dict(zip(a['pos'], a['y'])); mb = dict(zip(b['pos'], b['y']))
            aaa = dict(zip(a['pos'], a['aa']))
            sh = sorted(set(ma) & set(mb))
            if len(sh) < 15: continue
            va = [ma[p] for p in sh]; vb = [mb[p] for p in sh]
            vc = [lut.get(aaa[p], g) for p in sh]
            r = sp(va, vb); q = partial(va, vb, vc)
            if r == r and q == q: rr.append(r); pp.append(q)
    if not rr: continue
    print(f'{f:<11}{len(rr):>6}{np.mean(rr):>10.3f}{np.mean(pp):>10.3f}'
          f'{np.mean(rr)-np.mean(pp):>8.3f}')
    raws.append(np.mean(rr)); pars.append(np.mean(pp)); wts.append(len(rr))

R = np.average(raws, weights=wts); P = np.average(pars, weights=wts)
print(f'\npair-weighted across {sum(wts)} pairs in {len(wts)} proteins')
print(f'  raw cross-polymorph agreement      {R:.3f}')
print(f'  controlling for identity lookup    {P:.3f}')
print(f'  removed by composition             {R-P:.3f}  ({100*(R-P)/R:.0f}% of it)')
print(f'\nfor reference: identity lookup predicts FoldX within a structure at 0.731,')
print(f'and 0.731^2 = {0.731**2:.3f} is what two independent realisations of a')
print(f'pure identity signal would correlate at. Observed raw is {R:.3f}.')
