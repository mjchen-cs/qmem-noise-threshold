"""One shared excitation (Supplementary Section S24): k system qubits (D = 2^k), memory = D groups of r qubits,
probe D^{-1/2} sum_i |i>|W_i>, W_i = one excitation shared evenly by group i. Every memory qubit is lost with probability eps, flagged.
1. K from full density matrices and equation (1) of the paper against the closed formula (S24, "Finite memories");
2. large r: K -> p D + (1-p)/D, p = 1-eps, which exceeds one iff eps < 1 - 1/(D+1);
3. heralded protocol: q = E min_i f_i, growth rate log2(2^k q)/k, and the smallest memory overhead with a rate above 0.02 bits.
Usage: python one_excitation.py"""
import itertools
from math import comb, log2
import numpy as np
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
def kron(ops):
    M = np.eye(1)
    for a in ops: M = np.kron(M, a)
    return M
def hadamard(k): return kron([np.array([[1, 1], [1, -1]])] * k)
def K_pattern(f):
    """K for kept fractions f_i: Bell measurement on the part with an excitation, Z basis on the system otherwise."""
    f = np.asarray(f, float); D = len(f); H = hadamard(int(log2(D)))
    kept = ((H @ np.sqrt(f / D)) ** 4).sum() / D / (f / D).sum() if f.sum() > 0 else 0.0
    g = (1 - f) / D; return kept + ((g ** 2).sum() / g.sum() if g.sum() > 1e-15 else 0.0)
def K_exact(k, r, p):
    pm = [comb(r, j) * p ** j * (1 - p) ** (r - j) for j in range(r + 1)]
    return sum(np.prod([pm[j] for j in js]) * K_pattern([j / r for j in js]) for js in itertools.product(range(r + 1), repeat=2 ** k))
def K_direct(k, r, p):
    D = 2 ** k; m = D * r; P_all = [kron(t) for t in itertools.product(PAULI, repeat=k)]; H = hadamard(k); total = 0.0
    psi = np.zeros((D,) + (2,) * m)
    for i in range(D):
        for a in range(r):
            e = [0] * m; e[i * r + a] = 1; psi[(i,) + tuple(e)] = 1 / np.sqrt(D * r)
    for pattern in itertools.product([0, 1], repeat=m):
        A = [q for q in range(m) if pattern[q]]; L = [q for q in range(m) if not pattern[q]]; dA = 2 ** len(A)
        T = psi.transpose([0] + [1 + q for q in A] + [1 + q for q in L]).reshape(D * dA, -1); r4 = (T @ T.T).reshape(D, dA, D, dA)
        W = []
        for i in range(D):
            idx = [A.index(i * r + a) for a in range(r) if i * r + a in A]; v = np.zeros(dA)
            for q in idx: v[1 << (len(A) - 1 - q)] = 1 / np.sqrt(len(idx))
            W.append(v)
        vac = np.zeros(dA); vac[0] = 1
        V = [np.kron(np.eye(D)[u], vac) for u in range(D)]
        V += [sum(H[c, i] * np.kron(np.eye(D)[i ^ b], W[i]) for i in range(D)) / np.sqrt(D) for b in range(D) for c in range(D)]
        V = np.array(V); assert np.linalg.eigvalsh(np.eye(D * dA) - V.T @ V).min() > -1e-9      # valid measurement
        ev = lambda X: np.real(np.einsum("xi,ij,xj->x", V, X, V))
        q = ev(np.kron(np.eye(D), np.einsum("iaib->ab", r4)) / D); ok = q > 1e-13
        n = np.array([ev(np.kron(P, np.einsum("ji,iajb->ab", P, r4)) / D) for P in P_all])
        total += p ** len(A) * (1 - p) ** len(L) * (n[:, ok] ** 2 / q[ok]).sum() / D
    return total
if __name__ == "__main__":
    print("1. density matrices against formula")
    for k, r, p in ((1, 1, .3), (1, 3, .3), (1, 4, .4), (2, 1, .25), (2, 2, .3)):
        a, b = K_direct(k, r, p), K_exact(k, r, p); print(f"   k={k} r={r} p={p}: {a:.10f} {b:.10f}"); assert abs(a - b) < 1e-9
    print("   k=2, eps=0.7:", {r: round(K_exact(2, r, .3), 4) for r in (2, 3, 4, 6, 8)})
    rng = np.random.default_rng(0)
    print("2. large r (sampled) against the limit")
    for k, eps in ((1, 2 / 3), (2, .75), (2, .8), (3, .85), (6, .95), (8, .99)):
        D = 2 ** k; p = 1 - eps; v = [K_pattern(rng.binomial(100000, p, D) / 100000) for _ in range(300)]
        print(f"   k={k} eps={eps:.4f} end point {1 - 1 / (D + 1):.4f}: K={np.mean(v):.4f} limit {p * D + (1 - p) / D:.4f}")
    print("3. heralded protocol: smallest memory overhead with rate > 0.02 bits")
    rng = np.random.default_rng(1)
    for eps in (.5, 2 / 3, .75, .8, .9, .95, .99):
        best = None
        for k in range(1, 11):
            for r in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
                q = (rng.binomial(r, 1 - eps, (4000 if k < 8 else 400, 2 ** k)).min(1) / r).mean(); rate = log2(2 ** k * q) / k if q > 0 else -9
                if rate > .02 and (best is None or 2 ** k * r / k < best[0]): best = (2 ** k * r / k, k, r, round(rate, 3))
        print(f"   eps={eps:.3f}: memory qubits per system qubit {best[0]:.1f} (k={best[1]}, r={best[2]}, rate {best[3]})")
