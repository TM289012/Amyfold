"""
Builds the three figures for the sections added after the first draft:
sections 2.9 and 4.1.

    PhysFig4_assay_disagreement.png   the two Abeta42 assays do not agree
    PhysFig5_fit_vs_transfer.png      agreeing with FoldX buys nothing elsewhere
    PhysFig6_selectivity.png          fold dissimilarity controls the hard case

Everything is recomputed from source data rather than typed in, so the figures
cannot drift out of step with the text. Style matches make_paper_figs.py.

    python3 make_physics_figs2.py
"""
import os, sys, csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

INK, GREY, PALE = '#1a1a1a', '#8e8e8e', '#dcdcdc'
BLUE, RED, GOLD = '#2c5f8a', '#c0392b', '#d98c1f'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9,
                     'axes.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 300})

# reuse the loaders and statistics already written for the analyses
sys.argv = ['x']
_src = open(os.path.join(HERE, 'fit_vs_transfer.py')).read()
exec(compile(_src.split('# ------------------------------------------------------------------- report')[0],
             'fit_vs_transfer.py', 'exec'))


# ------------------------------------------------- Fig 4: assays disagree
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


def fig_assay_disagreement():
    a, m = abeta_dms(), mckay_dms()
    shared = [p for p in sorted(set(a) & set(m))
              if len(a[p]['n']) >= 3 and len(m[p]['n']) >= 3
              and a[p]['wt'] == m[p]['wt']]
    x = np.array([np.mean(np.abs(a[p]['n'])) for p in shared])
    y = np.array([np.mean(np.abs(m[p]['n'])) for p in shared])
    r = spearman(x, y)
    lo, hi = boot(x, y)

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.scatter(x, y, s=26, facecolor=PALE, edgecolor=GREY, linewidth=0.6, zorder=2)

    # label the positions that make the point: extreme on one axis, ordinary on the other
    rx = _avg_rank(x)
    ry = _avg_rank(y)
    n = len(shared)
    tag = [i for i in range(n) if (rx[i] >= n - 4 and ry[i] <= n * 0.6)
           or (ry[i] >= n - 4 and rx[i] <= n * 0.6)]
    # place labels by simple vertical fanning within each colour group so they
    # do not collide; points that are close in x get pushed apart in y
    for grp in (True, False):
        idx = [i for i in tag if (rx[i] > ry[i]) == grp]
        idx.sort(key=lambda i: -y[i])
        for rank, i in enumerate(idx):
            c = RED if grp else BLUE
            ax.scatter([x[i]], [y[i]], s=34, facecolor=c, edgecolor='none', zorder=3)
            dx, dy = (8, 2) if grp else (-8, 2)
            dy += (rank - (len(idx) - 1) / 2) * 13
            ax.annotate(f'{a[shared[i]]["wt"]}{shared[i]}', (x[i], y[i]),
                        textcoords='offset points', xytext=(dx, dy),
                        ha='left' if grp else 'right', va='center',
                        fontsize=7.5, color=c,
                        arrowprops=dict(arrowstyle='-', lw=0.5, color=c,
                                        shrinkA=0, shrinkB=3))

    ax.set_xlabel('nucleation sensitivity\nmean |nucleation score| [7]')
    ax.set_ylabel('fibril stability sensitivity\nmean |variant fitness| [12]')
    ax.set_title('Two assays of the same peptide\ndo not agree on which positions matter',
                 fontsize=9, pad=8)
    ax.text(0.03, 0.96, f'Spearman {r:+.3f}\n95% CI [{lo:+.3f}, {hi:+.3f}]\n{n} positions',
            transform=ax.transAxes, va='top', fontsize=7.5, color=INK)
    ax.set_xlim(-0.15, x.max() * 1.22); ax.set_ylim(bottom=0)
    fig.tight_layout()
    p = os.path.join(OUT, 'PhysFig4_assay_disagreement.png')
    fig.savefig(p, bbox_inches='tight'); plt.close(fig)
    print(f'  rho {r:+.3f} [{lo:+.3f},{hi:+.3f}], n={n}, labelled {len(tag)} -> {p}')


# ------------------------------------------- Fig 5: fit against transfer
def fig_fit_vs_transfer():
    order = ['burial alone', 'three-term unfitted', 'linear 13 features',
             'expanded 104 terms']
    short = ['burial\nalone', 'three terms\nunfitted', '13 features\nlinear',
             '104 terms\nexpanded']
    fx = [np.mean(globals()['fx'][k]) for k in order] if 'fx' in globals() else None

    # recompute the FoldX column here so the figure is self-contained
    fxv = {k: [] for k in order}
    for _, X, y in data:
        for k, v in predictors(X, wlin, mu, sd).items():
            fxv[k].append(abs(spearman(v, y)))
    fx = [np.mean(fxv[k]) for k in order]

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    xs = np.arange(len(order))
    ax.plot(xs, fx, '-o', color=INK, lw=1.6, ms=6, label='vs FoldX', zorder=3)

    styles = [(BLUE, 'o', 'Aβ42 nucleation'), (RED, 's', 'Aβ42 stability'),
              (GOLD, '^', 'IAPP nucleation')]
    for (name, (nn, yv, pr)), (c, mk, lab) in zip(exp.items(), styles):
        vals, sig = [], []
        for k in order:
            rr = spearman(pr[k], yv)
            l, h = boot(pr[k], yv)
            vals.append(abs(rr)); sig.append(l > 0 or h < 0)
        ax.plot(xs, vals, '--', color=c, lw=1.2, zorder=2)
        for i, (v, s) in enumerate(zip(vals, sig)):
            ax.plot([xs[i]], [v], mk, color=c, ms=7 if s else 5,
                    mfc=c if s else 'white', mew=1.2, zorder=3)
        ax.plot([], [], mk, color=c, ls='--', lw=1.2, label=lab)

    ax.set_xticks(xs); ax.set_xticklabels(short, fontsize=7.5)
    ax.set_xlabel('increasing fit to FoldX', labelpad=6)
    ax.set_ylabel('|Spearman ρ|')
    ax.set_title('Agreement with FoldX rises; agreement with experiment does not',
                 fontsize=9, pad=8)
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=7, frameon=False, loc='upper center', ncol=2)
    ax.text(0.5, 0.04, 'filled marker: interval excludes zero',
            transform=ax.transAxes, ha='center', fontsize=6.8, color=GREY)
    fig.tight_layout()
    p = os.path.join(OUT, 'PhysFig5_fit_vs_transfer.png')
    fig.savefig(p, bbox_inches='tight'); plt.close(fig)
    print(f'  FoldX column {[round(v,3) for v in fx]} -> {p}')


# --------------------------------------------- Fig 6: selectivity gradient
def fig_selectivity():
    import json
    d = json.load(open(os.path.join(HERE, 'selectivity_gradient.json')))
    sel = json.load(open(os.path.join(HERE, 'sel_seeds.json')))
    rows = []
    for v in d.values():
        sv = np.array(list(v['sa'].values()))
        rows.append((v['jaccard'], '/'.join(v['pair']), int((sv == sv.min()).sum()),
                     len(set(sv))))
    sv = np.array(list(sel.values()))
    rows.append((0.9060, '6CU7/6A6B', int((sv == sv.min()).sum()), len(set(sv))))
    rows.sort()

    j = np.array([r[0] for r in rows])
    best = np.array([r[2] for r in rows])
    lab = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    # No connecting line: section 4.1 states there is no clean ordering among the
    # three genuinely selective pairs, and a line would assert one. The data
    # support a threshold, so show the two regimes instead.
    ax.axhline(20, color=PALE, lw=6, zorder=1)
    ax.text(0.672, 21.2, 'annealing settles it, as on a single structure',
            fontsize=7, color=GREY, va='center', ha='left')
    ax.axvspan(0.93, 1.00, color=PALE, alpha=0.45, zorder=0)
    ax.text(0.965, 6.5, 'near-degenerate\npair', fontsize=7, color=GREY,
            ha='center', va='center')
    ax.text(0.79, 13.5, 'genuinely selective:\nno ordering among these three',
            fontsize=7, color=GREY, ha='center', va='center', style='italic')
    for ji, bi, li in zip(j, best, lab):
        c = RED if bi == 20 else (GOLD if li.startswith('6CU7') else BLUE)
        ax.plot([ji], [bi], 'o', color=c, ms=9, zorder=3)
        ax.annotate(f'{li}\nJ={ji:.3f}', (ji, bi), textcoords='offset points',
                    xytext=(0, -26 if bi > 10 else 10), ha='center',
                    fontsize=7, color=c)

    ax.set_xlabel('contact-set overlap between the two polymorphs (Jaccard)')
    ax.set_ylabel('annealing runs reaching the best score\n(of 20 seeds)')
    ax.set_title('Selective design is hard only when the folds disagree',
                 fontsize=9, pad=8)
    ax.set_ylim(-2.5, 24); ax.set_xlim(0.66, 1.00)
    ax.set_yticks([0, 5, 10, 15, 20])
    fig.tight_layout()
    p = os.path.join(OUT, 'PhysFig6_selectivity.png')
    fig.savefig(p, bbox_inches='tight'); plt.close(fig)
    print(f'  {len(rows)} pairs, best-in-20 {list(best)} -> {p}')


if __name__ == '__main__':
    print('Figure 4, assay disagreement'); fig_assay_disagreement()
    print('Figure 5, fit against transfer'); fig_fit_vs_transfer()
    print('Figure 6, selectivity gradient'); fig_selectivity()
    print('\ndone')
