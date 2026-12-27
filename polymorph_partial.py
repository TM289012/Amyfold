"""Cross-polymorph agreement in FoldX profiles, before and after adjusting
for residue identity.

Polymorphs of one protein share a sequence, so an identity lookup predicts
their FoldX profiles identically and some agreement between them follows from
that alone. Van der Kant et al. and Connor et al. both report the raw
agreement, at 0.61 to 0.95, and read it as evidence of a shared structural
framework. Neither runs the identity control.

Positions are compared only where both structures carry the same residue,
since family membership does not guarantee a shared sequence at a shared
residue number. Four proteins fail that test badly: serum amyloid A agrees at
7% of shared positions and hnRNP at 17%. Set POLYMORPH_ALL_POSITIONS=1 to
compare every shared position regardless, which is the sensitivity reported
alongside.

Intervals resample whole proteins, so the pairs one protein contributes travel
together.

    AMYFOLD_STRUCTURES=/path/to/structures python3 polymorph_partial.py
"""
import os, sys, glob, json
import numpy as np

import os
MATCHED = os.environ.get('POLYMORPH_ALL_POSITIONS', '') == ''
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
            aaa = dict(zip(a['pos'], a['aa'])); bbb = dict(zip(b['pos'], b['aa']))
            sh = sorted(set(ma) & set(mb))
            # The argument requires that both polymorphs carry the SAME residue
            # at each position compared, since the control predicts from identity.
            # Family membership alone does not guarantee that.
            if MATCHED:
                sh = [p for p in sh if aaa[p] == bbb[p]]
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
print(f'  relative decline on adjustment     {100*(R-P)/R:.0f}%')

# Protein-level uncertainty. Pairs within one protein are not independent, so
# whole proteins are resampled and every pair they contribute travels with them.
_rng = np.random.default_rng(37)
_names = list(range(len(raws)))
_br, _bp = [], []
for _ in range(10000):
    pick = _rng.choice(_names, len(_names))
    w = np.array([wts[i] for i in pick], float)
    _br.append(float(np.average([raws[i] for i in pick], weights=w)))
    _bp.append(float(np.average([pars[i] for i in pick], weights=w)))
print(f'  raw, resampling {len(raws)} proteins          '
      f'[{np.percentile(_br,2.5):.3f}, {np.percentile(_br,97.5):.3f}]')
print(f'  adjusted, resampling {len(raws)} proteins     '
      f'[{np.percentile(_bp,2.5):.3f}, {np.percentile(_bp,97.5):.3f}]')
print()
print('A partial correlation rescales residuals. It does not partition explained')
print('signal and it does not establish what the remaining agreement is caused by.')
print('Report the raw and adjusted estimates side by side.')
