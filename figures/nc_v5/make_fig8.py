# Fig. 8: lifetime of the advantage under native memory noise.
# a, b: IBM ibm_kingston, 16 Bell pairs stored for t microseconds (X echo, Pauli frame); c: Origin Wukong 180, 9 pairs,
# N echo pairs. Data: ../figs/ibm_data (IBM_ibm_kingston_life/summary.json, MS_summary_origin_life.json).
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, ORANGE, GREY = '#257de0', '#f47230', '#666666'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'lines.linewidth': 1.3})
import os
D = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')) + '/'
S = json.load(open(D + 'IBM_ibm_kingston_life/summary.json'))
t = np.round(np.array([r['t_us'] for r in S]) / 5) * 10.05   # actual storage time: 10.05 us per echo block
nu = np.array([r['nu'] for r in S]) ** 0.75; sl = np.array([r['sumlam2'] for r in S])
# nu = (G_X G_Y G_Z)^(1/3) from the analysis; the per-site factor of the paper is mu = (G_I G_X G_Y G_Z)^(1/4) = nu^(3/4)

def crossing(x, y, level, log=True):
    i = np.argmax(y < level)
    if i == 0: return np.nan
    f = np.log if log else (lambda v: v)
    return float(np.interp(f(level), [f(y[i]), f(y[i - 1])], [x[i], x[i - 1]]))

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
for a, Y, lev, lab, ylim in ((ax[0], nu, 0.5, r'$\mu_j$ (per site)', (0, 1)), (ax[1], sl, 1.0, r'$\sum\lambda^2$ of the stored pair', (0, 3))):
    a.axhspan(0, lev, color='#ececec', lw=0); a.axhline(lev, color='k', lw=0.8)
    for j in range(Y.shape[1]):
        a.plot(t, Y[:, j], '-', color=BLUE, alpha=0.25, lw=0.8)
    med = np.median(Y, 1); a.plot(t, med, '-o', color=BLUE, ms=3, label='median of 16 pairs')
    c = crossing(t, med, lev); a.axvline(c, color=GREY, ls='--', lw=0.8)
    a.text(c + 3, ylim[1] * 0.04, f'{c:.0f} µs', color=GREY)
    a.set_xlabel(r'storage time $t$ (µs)'); a.set_ylabel(lab); a.set_ylim(*ylim); a.set_xlim(0, 145)
    print(lab, 'median crossing', round(c, 1), 'us; per-pair crossings',
          np.round([crossing(t, Y[:, j], lev) for j in range(Y.shape[1])], 1))
ax[0].legend(loc='upper right', handlelength=1.5)
O = json.load(open(D + 'MS_summary_origin_life.json'))
keys = ['bare_dz100'] + [f'bare_id{n}' for n in (32, 64, 96, 128, 192, 256)]; Ns = np.array([0, 32, 64, 96, 128, 192, 256])
nuO = np.array([[O[k]['nu_sites'][str(j)] for j in range(9)] for k in keys]) ** 0.75
c3 = ax[2]; c3.axhspan(0, 0.5, color='#ececec', lw=0); c3.axhline(0.5, color='k', lw=0.8)
for j in range(9):
    c3.plot(Ns, nuO[:, j], '-', color=ORANGE, alpha=0.3, lw=0.8)
medO = np.median(nuO, 1); c3.plot(Ns, medO, '-o', color=ORANGE, ms=3, label='median of 9 pairs')
cO = crossing(Ns, medO, 0.5); c3.axvline(cO, color=GREY, ls='--', lw=0.8); c3.text(cO + 6, 0.04, f'{cO:.0f} pairs', color=GREY)
c3.set_xlabel(r'echo pairs $N$'); c3.set_ylabel(r'$\mu_j$ (per site)'); c3.set_ylim(0, 1); c3.set_xlim(0, 260)
c3.legend(loc='upper right', handlelength=1.5)
print('Origin median crossing', round(cO, 1), 'echo pairs')
for a, l in zip(ax, 'abc'):
    a.text(-0.2, 1.04, l, transform=a.transAxes, fontweight='bold', fontsize=10)
ax[0].set_title('ibm_kingston', fontsize=8, color=GREY); ax[1].set_title('ibm_kingston', fontsize=8, color=GREY)
ax[2].set_title('Wukong 180', fontsize=8, color=GREY)
fig.tight_layout(w_pad=1.6); fig.savefig('fig8.pdf'); fig.savefig('fig8.png', dpi=200)
