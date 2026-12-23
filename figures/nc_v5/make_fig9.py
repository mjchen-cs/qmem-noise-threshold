# Fig. 9: identification of a hidden Pauli operator on ibm_kingston. Data: success rates printed by ibm_run.py analyze
# (non-overlapping blocks of N uses, at most --maxblocks per hidden operator); predictions: ibm_predict.py (a2_predict.py)
# from the letter factors of the lifetime runs, no fitted parameter (a: run 'life', 16 pairs; b: run 'life4', 12 pairs,
# same echo blocks as the storage sweep).
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hardware')); from ibm_predict import predict
from statsmodels.stats.proportion import proportion_confint
BLUE, PURPLE, GREY = '#257de0', '#6a4ce2', '#666666'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'lines.linewidth': 1.3})
NP = 10
# (n, storage us): (pool, maxblocks, {N: rate})
data = {(12, 0.0): (512, 1000, {32: 0.05, 64: 0.51, 128: 0.93, 256: 1.00, 512: 1.00}),
        (16, 0.0): (512, 1000, {128: 0.38, 256: 0.85, 512: 1.00}),
        (12, 4.16): (2048, 8, {64: 0.03, 128: 0.11, 256: 0.47, 512: 0.82, 1024: 1.00, 2048: 1.00}),
        (12, 8.32): (4096, 8, {256: 0.11, 512: 0.23, 1024: 0.55, 2048: 0.80, 4096: 1.00}),
        (12, 12.48): (4096, 8, {512: 0.09, 1024: 0.10, 2048: 0.35, 4096: 0.70})}
def pts(key):
    pool, mb, d = data[key]; Ns = sorted(d); out = []
    for N in Ns:
        nb = NP * min(pool // N, mb); k = int(round(d[N] * nb)); lo, hi = proportion_confint(k, nb, 0.05, 'wilson')
        out.append((N, k / nb, max(0, k / nb - lo), max(0, hi - k / nb), k, nb))
    return out
def draw(ax, key, col, label, run, mk='o'):
    n, t = key; v = pts(key)
    Ng = np.unique(2 * np.round(2 ** np.arange(3, 12.01, 0.125)).astype(int)); pr, _ = predict(n, t, list(Ng), run=run)
    ax.plot(Ng, [pr[N] for N in Ng], '-', color=col, lw=1, alpha=0.75)
    ax.errorbar([x[0] for x in v], [x[1] for x in v], yerr=[[x[2] for x in v], [x[3] for x in v]], fmt=mk, ms=3.5,
                color=col, capsize=0, elinewidth=1, label=label)
    print(key, ' '.join(f'N={x[0]}:{x[4]}/{x[5]}' for x in v))
fig, ax = plt.subplots(1, 2, figsize=(7.2 * 0.8, 2.5))
a = ax[0]
draw(a, (12, 0.0), BLUE, '$n=12$', 'life'); draw(a, (16, 0.0), PURPLE, '$n=16$', 'life')
for n, col in ((12, BLUE), (16, PURPLE)):
    a.annotate('', xy=(2 ** n, 0.02), xytext=(2 ** n, 0.22), arrowprops=dict(arrowstyle='->', color=col, lw=1))
    a.text(2 ** n, 0.26, f'$2^{{{n}}}$', color=col, ha='center')
a.set_xscale('log', base=2); a.set_xlim(12, 2 ** 17); a.set_xticks([2 ** k for k in (4, 6, 8, 10, 12, 14, 16)])
a.text(2 ** 14, 0.45, 'scale without\nmemory', color=GREY, ha='center', fontsize=7)
a.set_title('no storage', fontsize=8, color=GREY)
b = ax[1]; cmap = plt.get_cmap('Oranges')
for i, t in enumerate((0.0, 4.16, 8.32, 12.48)):
    col = cmap(0.35 + 0.65 * i / 3)
    draw(b, (12, t), col, f'{t:.0f} µs' if t else '0 µs', 'life4', mk='os^D'[i])
b.annotate('', xy=(2 ** 12, 0.02), xytext=(2 ** 12, 0.22), arrowprops=dict(arrowstyle='->', color=GREY, lw=1))
b.text(2 ** 12, 0.26, '$2^{12}$', color=GREY, ha='center')
b.set_xscale('log', base=2); b.set_xlim(12, 2 ** 13.5); b.set_xticks([2 ** k for k in (4, 6, 8, 10, 12)])
b.set_title('$n=12$, storage time $t$', fontsize=8, color=GREY)
b.legend(loc='upper left', handlelength=1, fontsize=7)
a.legend(loc='upper left', handlelength=1)
for x, l in zip(ax, 'ab'):
    x.set_xlabel('channel uses $N$'); x.set_ylim(-0.03, 1.05)
    x.text(-0.2, 1.04, l, transform=x.transAxes, fontweight='bold', fontsize=10)
ax[0].set_ylabel('probability of identifying $P$')
fig.tight_layout(w_pad=2.0); fig.savefig('fig9.pdf'); fig.savefig('fig9.png', dpi=200)
