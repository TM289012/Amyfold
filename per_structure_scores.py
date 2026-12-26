"""Per-structure table underlying the Section 3 comparison.

One row per structure: identifier, the protein group it was held out with, the
number of scored positions, and the SIGNED agreement with FoldX for the
identity lookup and for the fitted model, under both Spearman and Kendall
tau-b. Spearman averages tied ranks.

Every figure in Section 3 is a mean over a column of this table, so any of them
can be recomputed, or recomputed on a subset, without rerunning the model.

    AMYFOLD_STRUCTURES=/path/to/structures python3 per_structure_scores.py
"""
import argparse, csv, io, os, sys, contextlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

with contextlib.redirect_stdout(io.StringIO()):     # ib prints its own report
    import identity_baseline as ib


def tau_b(a, b):
    """Kendall tau-b, which corrects for ties in either variable."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    c = d = ta = tb = 0
    for i in range(n - 1):
        da, db = a[i + 1:] - a[i], b[i + 1:] - b[i]
        s = np.sign(da) * np.sign(db)
        c += int((s > 0).sum())
        d += int((s < 0).sum())
        ta += int((da == 0).sum())
        tb += int((db == 0).sum())
    n0 = n * (n - 1) // 2
    den = np.sqrt(max(n0 - ta, 0) * max(n0 - tb, 0))
    return float((c - d) / den) if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="per_structure_scores.csv")
    args = ap.parse_args()

    data = ib.data
    fams = sorted({d["fam"] for d in data})
    rows = []
    for f in fams:
        tr = [d for d in data if d["fam"] != f]
        te = [d for d in data if d["fam"] == f]

        lut, cnt = {}, {}
        for d in tr:
            for a, v in zip(d["aa"], d["y"]):
                lut[a] = lut.get(a, 0.0) + v
                cnt[a] = cnt.get(a, 0) + 1
        lut = {a: lut[a] / cnt[a] for a in lut if cnt[a] >= 3}
        gmean = float(np.mean([d["y"].mean() for d in tr]))
        w = ib.ridge(np.vstack([d["X"] for d in tr]),
                     np.concatenate([d["y"] for d in tr]))

        for d in te:
            ident = np.array([lut.get(a, gmean) for a in d["aa"]])
            fit = np.hstack([d["X"], np.ones((len(d["X"]), 1))]) @ w
            rows.append(dict(
                pdb=d["pdb"], group=f, protein=d["prot"][:40],
                positions=int(d["n"]),
                identity_spearman=round(ib.spearman(ident, d["y"]), 4),
                fitted_spearman=round(ib.spearman(fit, d["y"]), 4),
                identity_tau_b=round(tau_b(ident, d["y"]), 4),
                fitted_tau_b=round(tau_b(fit, d["y"]), 4)))

    rows.sort(key=lambda r: (r["group"], r["pdb"]))
    with open(args.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"wrote {args.out}: {len(rows)} structures in "
          f"{len({r['group'] for r in rows})} groups\n")
    print(f"{'column':<22}{'mean':>9}{'|mean|':>9}")
    for k in ("identity_spearman", "fitted_spearman",
              "identity_tau_b", "fitted_tau_b"):
        v = np.array([r[k] for r in rows])
        print(f"  {k:<20}{v.mean():>9.4f}{np.abs(v).mean():>9.4f}")
    ds = np.array([r["fitted_spearman"] - r["identity_spearman"] for r in rows])
    dt = np.array([r["fitted_tau_b"] - r["identity_tau_b"] for r in rows])
    print(f"\n  paired difference, Spearman  {ds.mean():+.4f}   "
          f"model ahead on {int((ds > 0).sum())} of {len(ds)}")
    print(f"  paired difference, tau-b     {dt.mean():+.4f}   "
          f"model ahead on {int((dt > 0).sum())} of {len(dt)}")


if __name__ == "__main__":
    main()
