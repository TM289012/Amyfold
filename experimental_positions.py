"""
Does amyfold rank positions the way experiment does?

Everything in section 2 is measured against FoldX. The obvious objection is that
FoldX is itself a model, so a high correlation shows only that two models agree.
This tests the ranking against experiment instead, using deep mutational scanning
of nucleation in two systems: amyloid-beta 42 and IAPP.

WHAT IS COMPARED
    amyfold predicts a per-residue free-energy contribution on a fibril
    structure. Negative means stabilising. Its stated claim is that it ranks
    positions WITHIN one structure.

    DMS measures, for every single substitution, the change in nucleation. A
    position where many substitutions change nucleation a lot is a position the
    experiment says matters. We summarise that as the mean absolute nucleation
    score over all single substitutions at that position.

PRE-SPECIFIED, BEFORE ANY CORRELATION WAS COMPUTED
    If amyfold's per-position ranking carries physical content rather than only
    FoldX's opinion, then positions it predicts to be MORE stabilising (more
    negative) should be positions where substitutions have LARGER absolute
    effect. The Spearman correlation between predicted dG and mean |nscore| is
    therefore predicted to be NEGATIVE, in both systems independently.

    Primary statistic  Spearman rho, per system, over positions present in both
                       the structure and the DMS library.
    Secondary          the same against the standard deviation of nscore at the
                       position, which does not assume effects are one-signed.
    Control            the same correlation using burial alone, the single
                       strongest raw feature, to show whether the fitted model
                       adds anything over a geometric descriptor.

    A result in the predicted direction in both systems supports section 2. A
    null or split result does not, and is reported as such.

This script makes no use of FoldX at any point.

    python experimental_positions.py
"""
import os, sys, glob
import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'amyfold'))
from amyfold import parse_pdb, compute_features, expand, COEF, INTERCEPT  # noqa

UP = os.environ.get('DMS_DIR', '/sessions/adoring-vigilant-fermat/mnt/uploads')
PDB = os.environ.get('PDB_DIR', UP)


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


def find(name):
    for d in (PDB, UP, HERE, os.path.join(HERE, 'amyfold')):
        for pat in (f'{name}.pdb', f'{name}-residue.pdb', f'{name}-window.pdb'):
            p = os.path.join(d, pat)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(name)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = _avg_rank(a)
    rb = _avg_rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def boot_ci(x, y, n=10000, seed=37):
    rng = np.random.default_rng(seed)
    v = [spearman(np.asarray(x)[i], np.asarray(y)[i])
         for i in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def amyfold_positions(pdb):
    """{resnum: (aa, predicted dG, burial)}"""
    pos, aa, X = compute_features(parse_pdb(find(pdb)))
    y = expand(X) @ COEF + INTERCEPT
    bur = X[:, 4]
    return {p: (aa[i], float(y[i]), float(bur[i])) for i, p in enumerate(pos)}


# ---------------------------------------------------------- amyloid-beta 42
def abeta_dms():
    """Seuma 2021 eLife, single amino acid changes. Pos 1 = Asp1 of Abeta."""
    f = os.path.join(UP, 'elife-63364-supp4-v2 (1).xlsx')
    ws = openpyxl.load_workbook(f, read_only=True)['1 aa change']
    rows = ws.iter_rows(values_only=True)
    hdr = [str(h) for h in next(rows)]
    iP, iW, iS = hdr.index('Pos'), hdr.index('WT_AA'), hdr.index('STOP')
    iN = hdr.index('nscore1')
    out = {}
    for r in rows:
        if r[iP] is None or r[iN] is None:
            continue
        if str(r[iS]).upper() == 'TRUE':
            continue
        try:
            p, n = int(r[iP]), float(r[iN])
        except (TypeError, ValueError):
            continue
        out.setdefault(p, {'wt': r[iW], 'n': []})['n'].append(n)
    return out


# ------------------------------------------------------------------- IAPP
IAPP = 'KCNTATCATQRLANFLVHSSNNFGAILSSTNVGSNTY'   # IAPP 1-37, mature peptide


def iapp_dms():
    """Badia 2026 Nat Commun. Single aa substitutions inferred by aligning each
    variant sequence to wild type; fitness_merged is the nucleation score."""
    f = os.path.join(UP, '41467_2026_70611_MOESM4_ESM.xlsx')
    ws = openpyxl.load_workbook(f, read_only=True)['Sheet1']
    rows = ws.iter_rows(values_only=True)
    hdr = [str(h) for h in next(rows)]
    iS, iF, iT = hdr.index('aa_seq'), hdr.index('fitness_merged'), hdr.index('Mutation_type')
    out = {}
    wt = None
    recs = []
    for r in rows:
        s, fit = r[iS], r[iF]
        if not s or fit is None:
            continue
        recs.append((str(s).strip().upper(), float(fit), str(r[iT])))
    # wild type is the sequence every single mutant differs from at one position
    from collections import Counter
    L = Counter(len(s) for s, _, _ in recs).most_common(1)[0][0]
    cand = [s for s, _, t in recs if len(s) == L and t.lower().startswith('wt')]
    wt = cand[0] if cand else IAPP
    if len(wt) != L:
        wt = IAPP
    for s, fit, t in recs:
        if len(s) != len(wt):
            continue
        diff = [i for i in range(len(s)) if s[i] != wt[i]]
        if len(diff) != 1:
            continue
        p = diff[0] + 1                       # 1-based in the mature peptide
        out.setdefault(p, {'wt': wt[diff[0]], 'n': []})['n'].append(fit)
    return out, wt


def report(label, dms, pdb, offset, check_wt=True):
    """offset: resnum_in_structure = dms_position + offset"""
    af = amyfold_positions(pdb)
    rows = []
    mismatch = 0
    for p, rec in sorted(dms.items()):
        r = p + offset
        if r not in af:
            continue
        aa, dg, bur = af[r]
        if check_wt and rec['wt'] and aa != rec['wt']:
            mismatch += 1
            continue
        if len(rec['n']) < 3:
            continue
        rows.append((p, aa, dg, bur, float(np.mean(np.abs(rec['n']))),
                     float(np.std(rec['n'], ddof=1))))
    print(f'\n{label}   structure {pdb}, offset {offset:+d}')
    if mismatch:
        print(f'   {mismatch} positions dropped: residue identity disagreed')
    if len(rows) < 8:
        print(f'   only {len(rows)} usable positions, not enough to report')
        return None
    p_, aa_, dg, bur, mabs, sd = (np.array(c) for c in zip(*rows))
    print(f'   {len(rows)} positions, {sum(len(dms[int(x)]["n"]) for x in p_)} substitutions')
    for name, exp in (('mean |nscore|', mabs), ('sd of nscore', sd)):
        r1 = spearman(dg, exp)
        lo, hi = boot_ci(dg, exp)
        r2 = spearman(bur, exp)
        verdict = ('as predicted' if hi < 0 else
                   'wrong sign' if lo > 0 else 'null, CI spans zero')
        print(f'   vs {name:<14s} amyfold rho {r1:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]'
              f'   {verdict}')
        print(f'   {"":<17s} burial  rho {r2:+.3f}   (control)')
    return dict(n=len(rows), rho=spearman(dg, mabs))


print(__doc__.split('PRE-SPECIFIED')[0].strip()[:0] or '', end='')
print('=' * 72)
print('PRE-SPECIFIED PREDICTION: Spearman(predicted dG, mean |nscore|) < 0')
print('=' * 72)

ab = abeta_dms()
print(f'\namyloid-beta: {len(ab)} positions in the DMS library')
# Abeta42 DMS position 1 = Asp1. Structures deposit Abeta42 as residues 1-42.
for pdb, off in (('5OQV', 0), ('2MXU', 0)):
    try:
        report('AMYLOID-BETA 42  (Seuma 2021)', ab, pdb, off)
    except FileNotFoundError:
        print(f'   {pdb} not found, skipped')

ia, wt = iapp_dms()
print(f'\nIAPP: {len(ia)} positions, wild type inferred as {wt}')
for pdb, off in (('6VW2', 0), ('6Y1A', 0)):
    try:
        report('IAPP  (Badia 2026)', ia, pdb, off)
    except FileNotFoundError:
        print(f'   {pdb} not found, skipped')
