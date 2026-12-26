"""Independent re-derivation. Nothing imported from the earlier scripts:
burial, loaders and statistics are all rewritten from the PDB and xlsx files,
then compared against what was reported."""
import os, re, math
import numpy as np, openpyxl
rng = np.random.default_rng(1)
UP = "/sessions/adoring-vigilant-fermat/mnt/uploads"
HERE = os.path.dirname(os.path.abspath(__file__))
POLAR = set("DEKRHNQSTY"); APOLAR = set("AVLIMFWC")
A3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
      'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
      'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def findf(n):
    for b in (HERE, UP, "/sessions/adoring-vigilant-fermat/mnt/outputs"):
        p = os.path.join(b, n)
        if os.path.exists(p): return p
    raise FileNotFoundError(n)

def burial(pdbs):
    zs, common = [], None
    for pdb in pdbs:
        cb = []
        for ln in open(findf(pdb)):
            if not ln.startswith("ATOM"): continue
            at, rs = ln[12:16].strip(), ln[17:20].strip()
            if at == "CB" or (at == "CA" and rs == "GLY"):
                cb.append((ln[21], int(ln[22:26]),
                           float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        ch = np.array([c[0] for c in cb]); rn = np.array([c[1] for c in cb])
        xyz = np.array([[c[2], c[3], c[4]] for c in cb])
        d = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        m = (d > 0) & (d < 8.0) & ~((ch[:, None] == ch[None, :]) & (abs(rn[:, None]-rn[None, :]) < 2))
        w = np.where(m, 1.0/np.where(d == 0, 1, d), 0).sum(1)
        per = {int(r): float(w[rn == r].mean()) for r in np.unique(rn)}
        common = set(per) if common is None else common & set(per)
        zs.append(per)
    common = sorted(common)
    arr = []
    for per in zs:
        v = np.array([per[r] for r in common]); arr.append((v-v.mean())/v.std())
    return dict(zip(common, np.mean(arr, 0)))

def abeta(bur):
    ws = openpyxl.load_workbook(findf('elife-63364-supp4-v2 (1).xlsx'), read_only=True)['1 aa change']
    it = ws.iter_rows(values_only=True); ix = {str(h): i for i, h in enumerate(next(it))}
    o = []
    for r in it:
        if r is None or r[ix['Pos']] is None: continue
        if str(r[ix['STOP']]).upper() in ('TRUE','1'): continue
        try: pos, s = int(r[ix['Pos']]), float(r[ix['nscore']])
        except (TypeError, ValueError): continue
        if math.isfinite(s) and pos in bur:
            o.append((pos, str(r[ix['WT_AA']]).strip(), str(r[ix['Mut']]).strip(), s))
    return o

def iapp(bur):
    WT = 'KCNTATCATQRLANFLVHSSNNFGAILSSTNVGSNTY'
    ws = openpyxl.load_workbook(findf('41467_2026_70611_MOESM4_ESM.xlsx'), read_only=True)['Sheet1']
    it = ws.iter_rows(values_only=True); ix = {str(h): i for i, h in enumerate(next(it))}
    o = []
    for r in it:
        if r is None or str(r[ix['Mutation_type']]).strip() != 'Singles': continue
        m = re.match(r'p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$', str(r[ix['HGVS_nomenclature']]))
        if not m: continue
        w, mu, pos = A3.get(m.group(1).upper()), A3.get(m.group(3).upper()), int(m.group(2))
        if w is None or mu is None or WT[pos-1] != w or pos not in bur: continue
        try: s = float(r[ix['fitness_merged']])
        except (TypeError, ValueError): continue
        if math.isfinite(s): o.append((pos, w, mu, s))
    return o

def cells(recs, bur, med):
    def g(ws, ms, b):
        return np.array([s for p, w, m, s in recs
                         if w in ws and m in ms and ((bur[p] > med) == b)])
    return g(POLAR, APOLAR, True), g(POLAR, APOLAR, False), g(APOLAR, POLAR, True), g(APOLAR, POLAR, False)

def bootci(f, n=20000):
    return np.percentile([f() for _ in range(n)], [2.5, 97.5])

print("="*76); print("INDEPENDENT AUDIT"); print("="*76)
for name, pdbs, loader, rep_p3 in (
        ("ABETA42", ['5OQV.pdb','2NAO-residue.pdb'], abeta, +0.730),
        ("IAPP",    ['6VW2.pdb','6Y1A.pdb'],          iapp,  -0.915)):
    bur = burial(pdbs); recs = loader(bur)
    med = float(np.median([bur[p] for p,_,_,_ in recs]))
    pab, pae, apb, ape = cells(recs, bur, med)
    p3 = (pab.mean()-pae.mean()) - (apb.mean()-ape.mean())
    print(f"\n{name}  n={len(recs)}  cells {len(pab)}/{len(pae)}/{len(apb)}/{len(ape)}")
    print(f"   P3 recomputed {p3:+.3f}   reported {rep_p3:+.3f}   "
          f"{'MATCH' if abs(p3-rep_p3)<0.01 else '*** MISMATCH ***'}")
    # --- is the 'second test' burial, or just polarity?
    ap_all = np.concatenate([apb, ape]); pa_all = np.concatenate([pab, pae])
    main_pol = ap_all.mean() - pa_all.mean()
    second  = apb.mean() - np.concatenate([pab, pae, ape]).mean()
    ci = bootci(lambda: rng.choice(apb,len(apb),True).mean()
                        - rng.choice(np.concatenate([pab,pae,ape]),len(pab)+len(pae)+len(ape),True).mean())
    print(f"   'second test' apolar->polar buried vs other three : {second:+.3f}  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print(f"   POLARITY MAIN EFFECT apolar->polar vs polar->apolar (burial ignored): {main_pol:+.3f}")
    bur_within = apb.mean() - ape.mean()
    ciw = bootci(lambda: rng.choice(apb,len(apb),True).mean() - rng.choice(ape,len(ape),True).mean())
    print(f"   BURIAL effect WITHIN apolar->polar only          : {bur_within:+.3f}  CI [{ciw[0]:+.3f}, {ciw[1]:+.3f}]")
    print(f"   -> the 'second test' is {'MOSTLY THE POLARITY MAIN EFFECT' if abs(main_pol)>abs(bur_within)*1.5 else 'carrying real burial signal'}")

print()
print("="*76); print("WHERE DOES BURIAL ACTUALLY DO ANY WORK?"); print("="*76)
for name, pdbs, loader in (("ABETA42", ['5OQV.pdb','2NAO-residue.pdb'], abeta),
                           ("IAPP", ['6VW2.pdb','6Y1A.pdb'], iapp)):
    bur = burial(pdbs); recs = loader(bur)
    med = float(np.median([bur[p] for p,_,_,_ in recs]))
    pab, pae, apb, ape = cells(recs, bur, med)
    print(f"\n{name}")
    for lab, b, e, want in (("polar->apolar  (model wants buried HIGHER)", pab, pae, "+"),
                            ("apolar->polar  (model wants buried LOWER) ", apb, ape, "-")):
        d = b.mean() - e.mean()
        ci = bootci(lambda: rng.choice(b,len(b),True).mean() - rng.choice(e,len(e),True).mean(), 10000)
        sig = ci[0] > 0 or ci[1] < 0
        agree = (d > 0) if want == "+" else (d < 0)
        verdict = ("as predicted" if agree else "OPPOSITE to prediction") if sig else "null"
        print(f"   {lab}  buried {b.mean():+.3f} (n={len(b)})  exposed {e.mean():+.3f} (n={len(e)})")
        print(f"      difference {d:+.3f}  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  -> {verdict}")
