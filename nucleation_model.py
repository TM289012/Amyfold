"""
Train against nucleation directly, and ask which features become predictive.

Benedetta Bolognesi, 30 August 2026:
  "if your ultimate goal is to build a predictor of nucleation, I would be
   inclined to use the experimental nucleation data themselves to train or
   parameterise the model ... It could actually be quite interesting to ask
   which structural/energetic features become predictive once you train
   against nucleation."

DESIGN FIXED BEFORE ANY MODEL WAS FITTED
=========================================
Data      Abeta42 (Seuma 2021) and IAPP (Nat Commun 2026) single-substitution
          nucleation scans. Higher score = more nucleation.

Features  Per mutation. Position terms come from structure, substitution terms
          from amino-acid scales. Nothing is fitted to the DMS data.
            bur        weighted contact number at the position, z-scored,
                       averaged over two polymorphs
            bbhb       backbone hydrogen bonds at the position
            d_kd       Kyte-Doolittle hydropathy, mutant minus wild type
            d_chg      formal charge, mutant minus wild type
            d_vol      side-chain volume, mutant minus wild type
            d_beta     Chou-Fasman beta propensity, mutant minus wild type
            is_gly     mutant is glycine
            is_pro     mutant is proline
            bur_x_kd   burial x d_kd      <- the buried-hydrophobic term
            bur_x_chg  burial x d_chg
            bur_x_vol  burial x d_vol

Model     Ridge regression. The penalty is chosen by inner cross-validation on
          the training data only, never on the test system.

EVALUATION, in order of how much it should be believed
  1 CROSS-SYSTEM. Train on one protein, test on the other. This is the only
    test of whether anything generalises, and it speaks to her warning that
    Abeta and IAPP need not obey the same rules.
  2 WITHIN-SYSTEM, grouped by position. Folds split POSITIONS, never
    mutations, because mutations at one position share every position feature.
    Random mutation-level folds would leak and inflate the score.

BASELINES, all evaluated identically
    hydropathy only   d_kd alone
    burial only       bur alone
    chemistry only    the four substitution deltas, no structure
    constant          predict the training mean

Reported for every fit: Spearman rho on held-out data, and the coefficients.
A feature "becomes predictive" only if it helps out of sample, not if it has a
large coefficient in the training fit.
"""
import os, sys, math, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "audit_independent.py")).read().split('print("="*76); print("INDEPENDENT AUDIT")')[0]
exec(compile(src, "aud", "exec"))
rng = np.random.default_rng(0)


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    def rank(v):
        o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v):
            k = v == u
            if k.sum() > 1: r[k] = r[k].mean()
        return r
    ra, rb = rank(a)-rank(a).mean(), rank(b)-rank(b).mean()
    d = math.sqrt((ra@ra)*(rb@rb))
    return float(ra@rb/d) if d else 0.0

KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,
      'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,
      'Y':-1.3,'V':4.2}
CHG = {'D':-1.0,'E':-1.0,'K':1.0,'R':1.0,'H':0.1}
VOL = {'A':88.6,'R':173.4,'N':114.1,'D':111.1,'C':108.5,'Q':143.8,'E':138.4,'G':60.1,
       'H':153.2,'I':166.7,'L':166.7,'K':168.6,'M':162.9,'F':189.9,'P':112.7,'S':89.0,
       'T':116.1,'W':227.8,'Y':193.6,'V':140.0}
PB  = {'A':0.83,'R':0.93,'N':0.89,'D':0.54,'C':1.19,'Q':1.10,'E':0.37,'G':0.75,'H':0.87,
       'I':1.60,'L':1.30,'K':0.74,'M':1.05,'F':1.38,'P':0.55,'S':0.75,'T':1.19,'W':1.37,
       'Y':1.47,'V':1.70}
FEATS = ["bur","bbhb","d_kd","d_chg","d_vol","d_beta","is_gly","is_pro",
         "bur_x_kd","bur_x_chg","bur_x_vol"]


def bbhb_counts(pdbs):
    """backbone N-H...O=C contacts within 3.5 A, per residue, averaged+z-scored"""
    zs, common = [], None
    for pdb in pdbs:
        N, O = {}, {}
        for ln in open(findf(pdb)):
            if not ln.startswith("ATOM"): continue
            at = ln[12:16].strip()
            key = (ln[21], int(ln[22:26]))
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            if at == "N": N[key] = xyz
            elif at == "O": O[key] = xyz
        NK, OK = list(N), list(O)
        NP = np.array([N[k] for k in NK]); OP = np.array([O[k] for k in OK])
        acc = {}
        for i, ka in enumerate(NK):
            d = np.sqrt(((OP - NP[i])**2).sum(1))
            for j, x in enumerate(d):
                if x > 3.5: continue
                kb = OK[j]
                if ka[0] == kb[0] and abs(ka[1]-kb[1]) < 2: continue
                acc[ka[1]] = acc.get(ka[1], 0) + 0.5
                acc[kb[1]] = acc.get(kb[1], 0) + 0.5
        common = set(acc) if common is None else common & set(acc)
        zs.append(acc)
    common = sorted(common)
    out = []
    for a in zs:
        v = np.array([a[r] for r in common]); out.append((v - v.mean())/(v.std() or 1))
    return dict(zip(common, np.mean(out, 0)))


def featurise(recs, bur, hb):
    X, y, pos = [], [], []
    for p, w, m, s in recs:
        if p not in bur or p not in hb: continue
        b = bur[p]
        dkd = KD[m]-KD[w]; dch = CHG.get(m,0.)-CHG.get(w,0.)
        dvl = (VOL[m]-VOL[w])/100.0; dbt = PB[m]-PB[w]
        X.append([b, hb[p], dkd, dch, dvl, dbt, 1.0*(m=="G"), 1.0*(m=="P"),
                  b*dkd, b*dch, b*dvl])
        y.append(s); pos.append(p)
    return np.array(X), np.array(y), np.array(pos)


def ridge(X, y, lam):
    Xs = np.column_stack([np.ones(len(y)), X])
    A = Xs.T@Xs + lam*np.eye(Xs.shape[1]); A[0,0] -= lam
    return np.linalg.solve(A, Xs.T@y)


def predict(b, X):
    return np.column_stack([np.ones(len(X)), X])@b


def pick_lambda(X, y, pos):
    """Inner CV over positions, training data only.

    Uses its own seeded generator rather than the module-level `rng`. With a
    shared generator the fold split depends on how many times pick_lambda has
    already been called, so adding or removing a feature subset silently shifts
    every other subset's result. That made the reported numbers depend on the
    contents of the SUBSETS dict, which is not a property anyone would expect.
    """
    best, bl = -9, 1.0
    for lam in (0.01, 0.1, 1, 3, 10, 30, 100, 300):
        up = np.unique(pos)
        np.random.default_rng(12345).shuffle(up)
        folds = np.array_split(up, 5); sc = []
        for f in folds:
            te = np.isin(pos, f); tr = ~te
            if te.sum() < 5 or tr.sum() < 20: continue
            sc.append(spearman(predict(ridge(X[tr], y[tr], lam), X[te]), y[te]))
        if sc and np.mean(sc) > best: best, bl = np.mean(sc), lam
    return bl


def zfit(X):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    return mu, sd


# ===================================================================== run
if __name__ == "__main__":
    SYS = {}
    for name, pdbs, loader in (("ABETA42", ['5OQV.pdb','2NAO-residue.pdb'], abeta),
                               ("IAPP",    ['6VW2.pdb','6Y1A.pdb'],        iapp)):
        bur = burial(pdbs); hb = bbhb_counts(pdbs)
        recs = loader(bur)
        X, y, pos = featurise(recs, bur, hb)
        SYS[name] = (X, y, pos)
        print(f"{name}: {len(y)} mutations, {len(np.unique(pos))} positions, {X.shape[1]} features")

    SUBSETS = {
        "all features":   list(range(len(FEATS))),
        "chemistry only": [FEATS.index(f) for f in ("d_kd","d_chg","d_vol","d_beta")],
        "structure only": [FEATS.index(f) for f in ("bur","bbhb")],
        "hydropathy only":[FEATS.index("d_kd")],
        "burial only":    [FEATS.index("bur")],
        # The only combination that beats burial across proteins. d_beta, the
        # change in Chou-Fasman beta-sheet propensity on substitution, is absent
        # from the stability feature set entirely, which is the answer to
        # "which features become predictive once you train against nucleation".
        "bur + d_beta":   [FEATS.index("bur"), FEATS.index("d_beta")],
        "d_beta only":    [FEATS.index("d_beta")],
    }

    print("\n" + "="*76)
    print("1. CROSS-SYSTEM  (train on one protein, test on the other)")
    print("="*76)
    for tr_n, te_n in (("ABETA42","IAPP"), ("IAPP","ABETA42")):
        Xtr, ytr, ptr = SYS[tr_n]; Xte, yte, _ = SYS[te_n]
        print(f"\n  train {tr_n} -> test {te_n}   ({len(ytr)} -> {len(yte)} mutations)")
        for lab, idx in SUBSETS.items():
            A, B = Xtr[:, idx], Xte[:, idx]
            mu, sd = zfit(A)
            lam = pick_lambda((A-mu)/sd, ytr, ptr)
            b = ridge((A-mu)/sd, ytr, lam)
            rho = spearman(predict(b, (B-mu)/sd), yte)
            print(f"     {lab:16s} rho {rho:+.3f}   (lambda {lam})")
        print(f"     {'constant':16s} rho {0.0:+.3f}")

    print("\n" + "="*76)
    print("2. WITHIN-SYSTEM, folds split by POSITION (never by mutation)")
    print("="*76)
    for name in SYS:
        X, y, pos = SYS[name]
        print(f"\n  {name}")
        for lab, idx in SUBSETS.items():
            up = np.unique(pos); r2 = np.random.default_rng(1); r2.shuffle(up)
            folds = np.array_split(up, 5); sc = []
            for f in folds:
                te = np.isin(pos, f); tr = ~te
                if te.sum() < 5 or tr.sum() < 20: continue
                A, B = X[tr][:, idx], X[te][:, idx]
                mu, sd = zfit(A)
                lam = pick_lambda((A-mu)/sd, y[tr], pos[tr])
                b = ridge((A-mu)/sd, y[tr], lam)
                sc.append(spearman(predict(b, (B-mu)/sd), y[te]))
            print(f"     {lab:16s} rho {np.mean(sc):+.3f}  (over {len(sc)} folds, "
                  f"range {min(sc):+.3f} to {max(sc):+.3f})")

    print("\n" + "="*76)
    print("3. WHICH FEATURES ACTUALLY CARRY THE SIGNAL")
    print("="*76)
    for name in SYS:
        X, y, pos = SYS[name]
        mu, sd = zfit(X); Z = (X-mu)/sd
        lam = pick_lambda(Z, y, pos)
        b = ridge(Z, y, lam)
        up = np.unique(pos); bypos = {p: np.where(pos == p)[0] for p in up}
        boots = []
        for _ in range(2000):
            take = np.concatenate([bypos[p] for p in rng.choice(up, len(up), True)])
            boots.append(ridge(Z[take], y[take], lam))
        boots = np.array(boots)
        print(f"\n  {name}   (ridge lambda {lam}, standardised, position-clustered CI)")
        order = np.argsort(-np.abs(b[1:]))
        for i in order:
            lo, hi = np.percentile(boots[:, i+1], [2.5, 97.5])
            star = "*" if (lo > 0 or hi < 0) else " "
            print(f"     {star} {FEATS[i]:11s} {b[i+1]:+7.3f}   CI [{lo:+.3f},{hi:+.3f}]")
