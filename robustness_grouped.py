"""Tie handling, burial, and the protein-group bootstrap for the identity
baseline comparison.

Reports Spearman with averaged ranks, Kendall tau-b, and Pearson for the
identity lookup and the fitted model against FoldX. Also partials the lookup
out of both, to separate what the fitted model adds from what residue identity
already supplies.

Every interval is given twice: resampling the 62 structures, and resampling the
27 protein groups with each group's structures travelling together. The second
is the one the manuscript reports.

The group labels are built in holdout order rather than file order. An earlier
version built them in file order, which attached 58 of the 62 scores to the
wrong group.

    AMYFOLD_STRUCTURES=/path/to/structures python3 robustness_grouped.py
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

def rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x)); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and x[o[j+1]] == x[o[i]]: j += 1
        r[o[i:j+1]] = (i+j)/2.0 + 1
        i = j+1
    return r
def pear(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float)
    if np.std(a)==0 or np.std(b)==0: return np.nan
    return float(np.corrcoef(a,b)[0,1])
def sp(a,b): return pear(rk(a), rk(b))
def tau_b(a, b):
    a, b = np.asarray(a,float), np.asarray(b,float); n=len(a)
    if n < 3: return np.nan
    da = a[:,None]-a[None,:]; db = b[:,None]-b[None,:]
    iu = np.triu_indices(n,1)
    sa, sb = np.sign(da[iu]), np.sign(db[iu])
    conc = float(np.sum(sa*sb))
    n0 = len(sa); t_a = float(np.sum(sa==0)); t_b = float(np.sum(sb==0))
    d = np.sqrt((n0-t_a)*(n0-t_b))
    return np.nan if d==0 else conc/d
def partial_rankres(a, b, c):
    """rank-transform, regress c out of a and b by OLS, correlate residuals."""
    A, B, C = rk(a), rk(b), rk(c)
    X = np.column_stack([C, np.ones(len(C))])
    ra = A - X @ np.linalg.lstsq(X, A, rcond=None)[0]
    rb = B - X @ np.linalg.lstsq(X, B, rcond=None)[0]
    return pear(ra, rb)
def ridge(X, y, lam=LAM):
    Xb = np.hstack([X, np.ones((len(X),1))])
    A = Xb.T@Xb + lam*np.eye(Xb.shape[1]); A[-1,-1] -= lam
    return np.linalg.solve(A, Xb.T@y)
def fx_of(p):
    fx={}
    with open(p, errors='ignore') as fh:
        for ln in fh:
            if ln.startswith('ATOM'):
                try: fx.setdefault((ln[21],int(ln[22:26])), float(ln[60:66]))
                except (ValueError,IndexError): pass
    return fx

atlas={}
for base in SEARCH:
    q=os.path.join(base,'atlas.json')
    if os.path.exists(q): atlas=json.load(open(q)); break
found={}
for base in SEARCH:
    for q in glob.glob(os.path.join(base,'*-residue.pdb')):
        found.setdefault(os.path.basename(q).replace('-residue.pdb',''), q)

data=[]
for pdb,path in found.items():
    try:
        res=parse_pdb(path); pos,aa,Xb=compute_features(res); fx=fx_of(path)
    except Exception: continue
    keys=list(res.keys())
    y=(np.array([fx.get(keys[i],np.nan) for i in range(len(pos))])
       if len(keys)==len(pos) else None)
    if y is None or np.isnan(y).any():
        first=sorted({k[0] for k in fx})[0]
        y=np.array([fx.get((first,p),np.nan) for p in pos])
    ok=~np.isnan(y)
    if ok.sum()<15 or np.nanstd(y[ok])<1e-9: continue
    f=family(atlas.get(pdb,{}).get('prot',''))
    if f=='other': f=f'other:{pdb}'
    data.append(dict(pdb=pdb,fam=f,aa=np.asarray(aa)[ok],
                     Xr=Xb[ok],X=expand(Xb[ok]),y=y[ok]))

fams=sorted({d['fam'] for d in data})
out={k:[] for k in ('id_sp','id_tau','id_pear','fit_sp','fit_tau',
                    'id_given_bur','fit_given_id_formula','fit_given_id_res',
                    'bur_given_id','ndistinct','npos')}
for f in fams:
    tr=[d for d in data if d['fam']!=f]; te=[d for d in data if d['fam']==f]
    s,c={},{}
    for d in tr:
        for a,v in zip(d['aa'],d['y']): s[a]=s.get(a,0.)+v; c[a]=c.get(a,0)+1
    lut={a:s[a]/c[a] for a in s if c[a]>=3}
    g=float(np.mean([d['y'].mean() for d in tr]))
    w=ridge(np.vstack([d['X'] for d in tr]), np.concatenate([d['y'] for d in tr]))
    for d in te:
        ident=np.array([lut.get(a,g) for a in d['aa']])
        pred=np.hstack([d['X'],np.ones((len(d['X']),1))])@w
        bur=d['Xr'][:,4]
        out['ndistinct'].append(len(np.unique(ident))); out['npos'].append(len(ident))
        out['id_sp'].append(abs(sp(ident,d['y'])))
        out['id_tau'].append(abs(tau_b(ident,d['y'])))
        out['id_pear'].append(abs(pear(ident,d['y'])))
        out['fit_sp'].append(abs(sp(pred,d['y'])))
        out['fit_tau'].append(abs(tau_b(pred,d['y'])))
        v=partial_rankres(ident,d['y'],bur);        out['id_given_bur'].append(abs(v) if v==v else np.nan)
        rab,rac,rbc=sp(pred,d['y']),sp(pred,ident),sp(d['y'],ident)
        den=np.sqrt((1-rac**2)*(1-rbc**2))
        out['fit_given_id_formula'].append(abs((rab-rac*rbc)/den) if den>0 else np.nan)
        v=partial_rankres(pred,d['y'],ident);       out['fit_given_id_res'].append(abs(v) if v==v else np.nan)
        v=partial_rankres(bur,d['y'],ident);        out['bur_given_id'].append(abs(v) if v==v else np.nan)

# out[...] is filled family by family in sorted order, not in `data` order,
# so the labels have to be built the same way or every score is attached to
# the wrong group.
FAMS = [d['fam'] for _f in sorted({x['fam'] for x in data})
        for d in data if d['fam'] == _f]
assert len(FAMS) == len(data)

# One million draws, not ten thousand. The paired Spearman difference sits a
# fraction of a thousandth from zero, so at 10,000 draws the lower limit of its
# interval crosses zero between seeds and the reported sign of the bound is an
# artefact of the simulation. Both resamplers below are vectorised and chunked
# so a million draws runs in seconds.
NDRAW = 1_000_000
CHUNK = 50_000

def _boot_means(sums, counts, ndraw, seed):
    """Bootstrap means over units, where unit k carries sums[k] over counts[k]
    observations. Sampling units rather than observations keeps each protein's
    structures together."""
    rng = np.random.default_rng(seed)
    k = len(sums); out = np.empty(ndraw)
    done = 0
    while done < ndraw:
        b = min(CHUNK, ndraw - done)
        idx = rng.integers(0, k, size=(b, k))
        out[done:done+b] = sums[idx].sum(1) / counts[idx].sum(1)
        done += b
    return out

def ci(v, n=NDRAW, seed=37):
    """Resample structures."""
    v = np.array([x for x in v if x == x])
    m = _boot_means(v, np.ones(len(v)), n, seed)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def ci_group(v, fams=None, n=NDRAW, seed=37):
    """Resample whole protein groups, keeping each group's structures together."""
    fams = FAMS if fams is None else fams
    pairs = [(f, x) for f, x in zip(fams, v) if x == x]
    buckets = {}
    for f, x in pairs: buckets.setdefault(f, []).append(x)
    names = list(buckets)
    sums = np.array([float(np.sum(buckets[nm])) for nm in names])
    counts = np.array([float(len(buckets[nm])) for nm in names])
    m = _boot_means(sums, counts, n, seed)
    vals = np.array([x for _, x in pairs])
    return vals.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(names)

def report_both(label, v):
    m,lo,hi = ci(v)
    _,glo,ghi,ng = ci_group(v)
    print(f'   {label:<30}{m:>7.3f}   structures [{lo:.3f}, {hi:.3f}]   '
          f'{ng} proteins [{glo:.3f}, {ghi:.3f}]')

print(f'{len(data)} structures\n')
print(f'ties: lookup gives a median of {np.median(out["ndistinct"]):.0f} distinct values '
      f'over a median of {np.median(out["npos"]):.0f} positions\n')
print('(1) IS IT A TIE ARTEFACT?')
print(f'{"":<34}{"Spearman":>10}{"Kendall tau-b":>16}{"Pearson":>10}')
for lab,k in (('identity lookup vs FoldX','id'),('fitted model vs FoldX','fit')):
    s_=ci(out[k+'_sp'])[0]; t_=ci(out[k+'_tau'])[0]
    p_=ci(out['id_pear'])[0] if k=='id' else float('nan')
    print(f'{lab:<34}{s_:>10.3f}{t_:>16.3f}{p_:>10.3f}')
r=ci(out['id_tau']); print(f'   identity tau-b 95% CI [{r[1]:.3f}, {r[2]:.3f}]')
r=ci(out['fit_tau']); print(f'   fitted   tau-b 95% CI [{r[1]:.3f}, {r[2]:.3f}]')
d=np.array([a-b for a,b in zip(out['fit_tau'],out['id_tau']) if a==a and b==b])
md = _boot_means(d, np.ones(len(d)), NDRAW, 37)
print(f'   fitted minus identity, tau-b: {d.mean():+.3f} '
      f'CI [{np.percentile(md,2.5):+.3f}, {np.percentile(md,97.5):+.3f}]')
print('\n(2) IS THE LOOKUP JUST PREDICTING BURIAL?')
for lab,k in (('identity vs FoldX | burial','id_given_bur'),
              ('burial vs FoldX | identity','bur_given_id')):
    m,lo,hi=ci(out[k]); print(f'   {lab:<32}{m:>7.3f}   [{lo:.3f}, {hi:.3f}]')
print('\n(3) PARTIAL METHOD, fitted vs FoldX controlling identity')
for lab,k in (('Pearson-partial formula','fit_given_id_formula'),
              ('explicit rank residuals','fit_given_id_res')):
    m,lo,hi=ci(out[k]); print(f'   {lab:<32}{m:>7.3f}   [{lo:.3f}, {hi:.3f}]')


print('\n' + '='*78)
print('PAIRED DIFFERENCES, structure-level against protein-group-level intervals')
print('='*78)
for lab, a, b in (('Spearman,  fitted - identity', 'fit_sp', 'id_sp'),
                  ('Kendall tau-b, fitted - identity', 'fit_tau', 'id_tau')):
    pairs=[(f,x-y) for f,x,y in zip(FAMS,out[a],out[b]) if x==x and y==y]
    fams_=[f for f,_ in pairs]; d=np.array([x for _,x in pairs])
    ms = _boot_means(d, np.ones(len(d)), NDRAW, 37)
    _,glo,ghi,ng = ci_group(d, fams_)
    print(f'  {lab:<34}{d.mean():+.4f}')
    print(f'      resampling {len(d)} structures : [{np.percentile(ms,2.5):+.4f}, {np.percentile(ms,97.5):+.4f}]')
    print(f'      resampling {ng} proteins   : [{glo:+.4f}, {ghi:+.4f}]')
    print(f'      fitted better on {int((d>0).sum())} of {len(d)} structures')
print()
print('Single-predictor means, both schemes:')
for lab,k in (('identity, Spearman','id_sp'),('fitted, Spearman','fit_sp'),
              ('identity, tau-b','id_tau'),('fitted, tau-b','fit_tau')):
    report_both(lab, out[k])
