"""Zero-parameter prediction of the identification success from the letter factors of the lifetime run.
Per hidden (P,s): each use gives chi_P(R') = s with probability (1+m)/2, m = prod_{j in supp P} lambda^{(j)}_{P_j}(t)
(per-site letter factors of the same pairs measured in the lifetime run, an independent data set). Wrong candidates are
treated as independent fair +-1 sums (exact for each single candidate; independence is the approximation).
Success = P(|S_true| beats the largest of M = 4^n - 2 wrong |S|), ties split at random."""
import json, numpy as np
from scipy.stats import binom
import os
D = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')) + '/'
S = json.load(open(D + 'IBM_ibm_kingston_life/summary.json'))
BLOCK_US = 10.05     # one echo block [2.5 us, X, 5 us, X, 2.5 us] of the 2026-12-23 runs (labelled t = 5 us per block)
T = np.round(np.array([r['t_us'] for r in S]) / 5) * BLOCK_US; LAM = {l: np.array([r['lam'][l] for r in S]) for l in 'XYZ'}   # (t, pair)

def hidden_ops(n, nP, seed):
    rng = np.random.default_rng(seed); out = []
    while len(out) < nP:
        P = [int(x) for x in rng.integers(4, size=n)]
        if any(P): out.append((P, int(rng.choice([-1, 1]))))
    return out

def load_life(name):
    """letter factors (t, pair) and actual storage times of a lifetime run"""
    S_ = json.load(open(D + name + '/summary.json')); M_ = json.load(open(D + name + '/manifest.json'))
    acts = [pb['meta'].get('store_actual_us') for pb in M_['pubs']]
    T_ = np.array(acts) if all(x is not None for x in acts) else np.round(np.array([r['t_us'] for r in S_]) / 5) * BLOCK_US
    return T_, {l: np.array([r['lam'][l] for r in S_]) for l in 'XYZ'}

RUNS = {'life': (T, LAM)}

def lam_at(t, run='life'):
    """per-site letter factors at storage time t (log-linear interpolation between measured times)"""
    if run not in RUNS:
        RUNS[run] = load_life('IBM_ibm_kingston_' + run)
    T_, L_ = RUNS[run]; out = {}
    for l in 'XYZ':
        L = np.clip(L_[l], 1e-6, None)
        out[l] = np.exp([np.interp(t, T_, np.log(L[:, j])) for j in range(L.shape[1])])
    return out

def p_success(m, N, n):
    M = 4.0 ** n - 2
    k = np.arange(N + 1); Sv = np.abs(2 * k - N)                   # |S| for k agreeing uses
    p0 = binom.pmf(k, N, 0.5); vals = np.unique(Sv)
    pv = np.array([p0[Sv == v].sum() for v in vals])
    cdf_lt = np.concatenate([[0], np.cumsum(pv)[:-1]]); cdf_le = np.cumsum(pv)
    with np.errstate(divide='ignore'):
        Flt = np.exp(M * np.log(np.clip(cdf_lt, 1e-300, 1))) * (cdf_lt > 0)
        Fle = np.exp(M * np.log(np.clip(cdf_le, 1e-300, 1)))
    win = dict(zip(vals, 0.5 * (Flt + Fle)))                        # beat all, ties split (approximately)
    pt = binom.pmf(k, N, (1 + m) / 2)
    return float(sum(pt[i] * win[Sv[i]] for i in range(N + 1)))

def predict(n, t, Ns, nP=10, run='life'):
    lam = lam_at(t, run); hid = hidden_ops(n, nP, 2000 + n)
    ms = [np.prod([lam['XYZ'[P[j] - 1]][j] for j in range(n) if P[j]]) for P, s in hid]
    return {N: float(np.mean([p_success(m, N, n) for m in ms])) for N in Ns}, ms

if __name__ == '__main__':
    for n, t in ((12, 0), (16, 0), (16, 30.15), (16, 60.3)):
        pr, ms = predict(n, t, [32, 64, 128, 256, 512])
        print(f'n={n} t={t}: signals {np.round(ms, 3)}\n   predicted', {k: round(v, 2) for k, v in pr.items()})
