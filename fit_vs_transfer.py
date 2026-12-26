"""
Is there a trade-off between agreeing with FoldX and predicting experiment?

Section 2.9 found that the fitted 104-term model reproduces FoldX at rho 0.760
but does not predict experimental per-position sensitivity, while burial alone
reproduces FoldX at only 0.202 and does predict it. That pairing invites an
obvious question: is this monotone? Does every increment of FoldX agreement cost
transfer to experiment?

Four predictors of increasing fit to FoldX, evaluated against both references:

    burial alone            no fitting, one feature
    three-term unfitted     no fitting, three chemistry terms at equal weight
    linear 13 features      ridge on FoldX, no interactions
    expanded 104 terms      ridge on FoldX with all pairwise products  (amyfold 0.2)

The FoldX column is the mean per-structure Spearman over the 62 annotated
structures. The experiment column is the Spearman between the predictor and mean
absolute nucleation score per position, averaged over the two fibril structures
per system, exactly as in section 2.9.

Sign convention: FoldX scores stability negatively and the experimental measure
rises with sensitivity, so a model that works shows |rho| against FoldX and a
NEGATIVE rho against experiment. Burial rises with both, so its experimental rho
is positive. Signs are reported as measured and magnitudes are what to compare.

PRE-SPECIFIED: if the trade-off is real, |rho| against experiment falls as |rho|
against FoldX rises, across all four rows. If the two are independent, the
experiment column will not order.

    python fit_vs_transfer.py
"""
import os, sys, glob
import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'amyfold'))
from amyfold import parse_pdb, compute_features, expand, COEF, INTERCEPT, FEATURES  # noqa

UP = os.environ.get('DMS_DIR', '/sessions/adoring-vigilant-fermat/mnt/uploads')
SEARCH = [UP, HERE, os.path.join(HERE, 'amyfold'),
          '/sessions/adoring-vigilant-fermat/mnt/outputs']
BAD = {'2NAO', '2E8D', '8C50', '8ENQ'}          # constant B-factor columns
iH, iA, iL, iB = (FEATURES.index(x) for x in ('hyd', 'aro', 'lad', 'bur'))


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


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = _avg_rank(a)
    rb = _avg_rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / d) if d else 0.0


def boot(a, b, n=10000, seed=37):
    rng = np.random.default_rng(seed)
    v = [spearman(np.asarray(a)[i], np.asarray(b)[i])
         for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def find(name):
    for d in SEARCH:
        for pat in (f'{name}.pdb', f'{name}-residue.pdb', f'{name}-window.pdb'):
            p = os.path.join(d, pat)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(name)


def foldx_set():
    """(X, y) per annotated structure, y from the B-factor column."""
    out = []
    seen = set()
    for d in SEARCH:
        for p in sorted(glob.glob(os.path.join(d, '*-residue.pdb'))):
            pdb = os.path.basename(p).split('-')[0].upper()
            if pdb in seen or pdb in BAD:
                continue
            res = parse_pdb(p)
            bf = {}
            for ln in open(p):
                if ln.startswith('ENDMDL'):
                    break
                if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
                    bf.setdefault(int(ln[22:26]), float(ln[60:66]))
            try:
                pos, aa, X = compute_features(res)
            except ValueError:
                continue
            y = np.array([bf.get(q, np.nan) for q in pos])
            if np.isnan(y).any() or np.ptp(y) == 0:
                continue
            seen.add(pdb)
            out.append((pdb, X, y))
    return out


def ridge(X, y, lam):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    ys = (y - y.mean()) / (y.std() + 1e-12)
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    return np.linalg.solve(A, Xs.T @ ys), X.mean(0), X.std(0) + 1e-12


def predictors(X, wlin, mu, sd):
    """Four predictions for one structure's feature matrix."""
    return {
        'burial alone':        X[:, iB],
        'three-term unfitted': X[:, iH] + X[:, iA] + X[:, iL],
        'linear 13 features':  ((X - mu) / sd) @ wlin,
        'expanded 104 terms':  expand(X) @ COEF + INTERCEPT,
    }


# ------------------------------------------------------ fit the linear model
data = foldx_set()
print(f'{len(data)} FoldX-annotated structures loaded')
Xall = np.vstack([d[1] for d in data])
yall = np.concatenate([d[2] for d in data])
wlin, mu, sd = ridge(Xall, yall, 50.0)

# ------------------------------------------------------- column 1: vs FoldX
fx = {k: [] for k in predictors(data[0][1], wlin, mu, sd)}
for _, X, y in data:
    for k, v in predictors(X, wlin, mu, sd).items():
        fx[k].append(abs(spearman(v, y)))

# -------------------------------------------------- column 2: vs experiment
def abeta_dms():
    ws = openpyxl.load_workbook(os.path.join(UP, 'elife-63364-supp4-v2 (1).xlsx'),
                                read_only=True)['1 aa change']
    rows = ws.iter_rows(values_only=True)
    h = [str(x) for x in next(rows)]
    iP, iW, iS, iN = h.index('Pos'), h.index('WT_AA'), h.index('STOP'), h.index('nscore')          # merged across the three replicates
    out = {}
    for r in rows:
        if r[iP] is None or r[iN] is None or str(r[iS]).upper() == 'TRUE':
            continue
        try:
            pos_i, ns = int(r[iP]), float(r[iN])
        except (TypeError, ValueError):
            continue
        out.setdefault(pos_i, {'wt': r[iW], 'n': []})['n'].append(ns)
    return out


def iapp_dms():
    ws = openpyxl.load_workbook(os.path.join(UP, '41467_2026_70611_MOESM4_ESM.xlsx'),
                                read_only=True)['Sheet1']
    rows = ws.iter_rows(values_only=True)
    h = [str(x) for x in next(rows)]
    iS, iF = h.index('aa_seq'), h.index('fitness_merged')
    recs = []
    for r in rows:
        if not r[iS] or r[iF] is None:
            continue
        try:
            recs.append((str(r[iS]).strip().upper(), float(r[iF])))
        except (TypeError, ValueError):
            continue
    wt = 'KCNTATCATQRLANFLVHSSNNFGAILSSTNVGSNTY'
    out = {}
    for s, f in recs:
        if len(s) != len(wt):
            continue
        d = [i for i in range(len(s)) if s[i] != wt[i]]
        if len(d) == 1:
            out.setdefault(d[0] + 1, {'wt': wt[d[0]], 'n': []})['n'].append(f)
    return out


def mckay_dms():
    """McKay 2025 PNAS, Abeta42 TPBLA variant fitness. The assay reports fibril
    STABILITY, not nucleation, which is what this model actually predicts.
    Higher fitness means less aggregation, so |fitness| is the per-position
    sensitivity, on the same footing as mean |nscore| for the nucleation sets."""
    import csv as _csv
    out = {}
    path = os.path.join(HERE, 'mckay_abeta42_fitness.csv')
    with open(path) as fh:
        for row in _csv.DictReader(r for r in fh if not r.startswith(('#', '"#'))):
            out.setdefault(int(row['pos']),
                           {'wt': row['wt'], 'n': []})['n'].append(float(row['fitness']))
    return out


SYSTEMS = [('Ab42 nucleation', abeta_dms, ('5OQV', '2MXU')),
           ('Ab42 STABILITY', mckay_dms, ('5OQV', '2MXU')),
           ('IAPP nucleation', iapp_dms, ('6VW2', '6Y1A'))]

exp = {}
for name, loader, pdbs in SYSTEMS:
    dms = loader()
    preds, feats = [], []
    for pdb in pdbs:
        pos, aa, X = compute_features(parse_pdb(find(pdb)))
        preds.append((dict(zip(pos, range(len(pos)))), aa, X))
    common = None
    for idx, aa, X in preds:
        ok = {p for p in idx
              if p in dms and dms[p]['wt'] == aa[idx[p]] and len(dms[p]['n']) >= 3}
        common = ok if common is None else (common & ok)
    common = sorted(common)
    y = np.array([np.mean(np.abs(dms[p]['n'])) for p in common])
    per = {}
    for idx, aa, X in preds:
        rows = np.array([idx[p] for p in common])
        for k, v in predictors(X[rows], wlin, mu, sd).items():
            per.setdefault(k, []).append(np.asarray(v, float))
    exp[name] = (len(common), y, {k: np.mean(v, axis=0) for k, v in per.items()})

# ------------------------------------------------------------------- report
print()
order = ['burial alone', 'three-term unfitted', 'linear 13 features',
         'expanded 104 terms']
hdr = f'{"predictor":<22}{"vs FoldX":>10}'
for name, (n, _, _) in exp.items():
    hdr += f'{name + f" (n={n})":>30}'
print(hdr)
print('-' * len(hdr))
for k in order:
    line = f'{k:<22}{np.mean(fx[k]):10.3f}'
    for name, (n, y, pr) in exp.items():
        r = spearman(pr[k], y)
        lo, hi = boot(pr[k], y)
        star = '*' if (lo > 0 or hi < 0) else ' '
        line += f'{f"{r:+.3f} [{lo:+.3f},{hi:+.3f}]{star}":>30}'
    print(line)
print('\n* interval excludes zero.  Compare magnitudes, not signs: burial rises')
print('  with both references, the fitted models score stability negatively.')


# ------------------------------- is burial actually BETTER, or just significant?
# "A clears zero and B does not" is not the same claim as "A beats B". Test the
# difference directly, on the same resampled positions for both predictors.
print()
print('paired bootstrap on the |rho| difference, burial minus each fitted model')
rng = np.random.default_rng(37)
for name, (n, y, pr) in exp.items():
    b = pr['burial alone']
    print(f'  {name}  n={n}')
    for k in order[1:]:
        o = pr[k]
        d = np.array([abs(spearman(b[i], y[i])) - abs(spearman(o[i], y[i]))
                      for i in (rng.integers(0, n, n) for _ in range(10000))])
        lo, hi = np.percentile(d, [2.5, 97.5])
        verdict = ('burial better' if lo > 0 else
                   'fitted better' if hi < 0 else 'not distinguishable')
        print(f'     vs {k:<21s} d|rho| {d.mean():+.3f}  '
              f'CI [{lo:+.3f},{hi:+.3f}]  {verdict}')
