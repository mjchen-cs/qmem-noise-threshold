# -*- coding: utf-8 -*-
"""A2: identification of a hidden Pauli operator P on n qubits from N channel uses.

Hidden channel: Lambda_(P,s)(rho) = (I + s tr(P rho) P)/2^n, realized EXACTLY by a Pauli twirl R drawn uniformly from the
commutant (s=+1) or anticommutant (s=-1) of P, fresh in every use. One use = one circuit with ONE shot: shots of the same
circuit share R and are not independent channel uses.

Protocols (same qubits, same session, shuffled together)
  bell     n Bell pairs (system s_j, memory m_j); the memory is stored for N_store echo pairs (twirled echo train on both qubits,
           as in run.py --idle); Bell measurement. Decoder (no noise model): P_hat = argmax_{P != I} |sum_t chi_P(R'_t)|,
           computed for all P at once by a Walsh-Hadamard transform.
  product  memoryless product protocol on the system qubits: random basis b_j and eigenstate o_j, twirl, measure b_j.
           Decoder: P_hat = argmax |sum_t [b_t = P on supp P] prod_{j in supp P} o_j o'_j|.
Each (protocol, n, store, hidden P) has a pool of --pool circuits; success(N) is estimated from non-overlapping blocks of N
uses of the pool, averaged over hidden operators (bootstrap over hidden operators for intervals).

Examples
  python ident.py --proto bell --n 9 --store 0,256 --nP 15 --pool 256 --mode dryrun --tag _t
  python ident.py --proto product --n 6 --nP 15 --pool 256 --mode origin --tag _a2
  python ident.py --analyze --proto bell --n 9 --mode origin --tag _a2
"""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from circuits import ENCODERS, pauli_ops, counts_to_logical
from cloud import BACKEND, JobFailed, DryRunner, OriginRunner
DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data"))
# (system, memory), ordered by measured quality so that the first n pairs are used: the first seven by nu at N = 0 in the
# lifetime scan (MS_origin_life), then two spares with good readout; 33-23 (system readout 0.92), 11-2 (coherent frame
# error, nu 0.50) and 94-104 (system readout 0.81, nu 0.40) only for n = 10-12. All twelve are disjoint, no shared couplers.
PAIRS = [(93, 102), (13, 3), (96, 106), (107, 98), (73, 64), (60, 70), (129, 138), (37, 28), (157, 148),
         (33, 23), (11, 2), (94, 104)]
PREP = {1: ("RY", np.pi / 2), 2: ("RX", -np.pi / 2), 3: None}; UNPREP = {1: ("RY", -np.pi / 2), 2: ("RX", np.pi / 2), 3: None}


def anti(P, R):
    P, R = np.asarray(P), np.asarray(R)
    xp, zp = (P == 1) | (P == 2), (P == 2) | (P == 3); xr, zr = (R == 1) | (R == 2), (R == 2) | (R == 3)
    return int(((xp & zr) ^ (zp & xr)).sum() % 2)


def draw_R(P, s, rng):
    while True:
        R = rng.integers(4, size=len(P))
        if 1 - 2 * anti(P, R) == s:
            return [int(x) for x in R]


def hidden_ops(n, nP, seed):
    rng = np.random.default_rng(seed); out = []
    while len(out) < nP:
        P = [int(x) for x in rng.integers(4, size=n)]
        if any(P): out.append((P, int(rng.choice([-1, 1]))))
    return out


def build(a):
    n = a.n; rng = np.random.default_rng(a.seed); recs = []
    hid = hidden_ops(n, a.nP, 1000 + n)                    # the same hidden operators for both protocols
    if a.proto == "bell":
        phys = [q for p in PAIRS[:n] for q in p]; blocks = [[2 * j, 2 * j + 1] for j in range(n)]
        shift = lambda ops, o: [(g, tuple(q + o for q in qs), tuple(p)) for g, qs, p in ops]
        for st in [int(x) for x in a.store.split(",")]:
            for h, (P, s) in enumerate(hid):
                for u in range(a.pool):
                    R = draw_R(P, s, rng); ops = []
                    for j in range(n):
                        ops += shift(ENCODERS["bare"], 2 * j)
                    ops += pauli_ops(R, [2 * j for j in range(n)])           # hidden channel on the system qubits
                    if st:
                        for q in range(2 * n):
                            T = [int(rng.integers(4))]
                            ops += pauli_ops(T, [q]) + [("BARRIER", (q,), ()), ("ECHO", (q,), (st,))] + pauli_ops(T, [q])
                    for j in range(n):
                        ops += list(reversed(shift(ENCODERS["bare"], 2 * j)))
                    recs.append(dict(key=f"bell_n{n}_st{st}_h{h}_u{u}", nq=2 * n, ops=ops,
                                     meta=dict(proto="bell", store=st, h=h, blocks=blocks)))
    else:
        phys = [p[0] for p in PAIRS[:n]]; blocks = [[j] for j in range(n)]
        for h, (P, s) in enumerate(hid):
            for u in range(a.pool):
                R = draw_R(P, s, rng); b = [int(x) for x in rng.integers(1, 4, size=n)]; o = [int(x) for x in rng.integers(2, size=n)]
                ops = []
                for j in range(n):
                    if o[j]: ops.append(("X", (j,), ()))
                    if PREP[b[j]]: ops.append((PREP[b[j]][0], (j,), (PREP[b[j]][1],)))
                ops += pauli_ops(R, list(range(n)))
                for j in range(n):
                    if UNPREP[b[j]]: ops.append((UNPREP[b[j]][0], (j,), (UNPREP[b[j]][1],)))
                recs.append(dict(key=f"prod_n{n}_h{h}_u{u}", nq=n, ops=ops,
                                 meta=dict(proto="product", store=0, h=h, b=b, o=o, blocks=blocks)))
    return phys, hid, recs


# ------------------------------------------------------------------ decoders
_RNG = np.random.default_rng(12345)


def wht(h):
    a = h.astype(float).copy(); D = len(a); step = 1
    while step < D:
        a = a.reshape(-1, 2, step); a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], 1).reshape(-1); step *= 2
    return a


def p_index(P, n):
    P = np.asarray(P); w = 2 ** np.arange(n)[::-1]
    return int((((P == 1) | (P == 2)).astype(int) @ w) * 2 ** n + (((P == 2) | (P == 3)).astype(int) @ w))


def decode_bell(zx, n):
    """zx: array (N, n, 2) of (z, x) bits per site = (z, x) bits of R'. Returns the index of P_hat (x_P, z_P bits)."""
    w = 2 ** np.arange(n)[::-1]
    idx = (zx[:, :, 0] @ w) * 2 ** n + (zx[:, :, 1] @ w)        # dual index (z_R, x_R): WHT gives sum (-1)^{x_P z_R + z_P x_R}
    h = np.bincount(idx, minlength=4 ** n); a = np.abs(wht(h)); a[0] = -1
    return int(_RNG.choice(np.flatnonzero(a == a.max())))     # ties broken at random


def decode_product(uses, n):
    """uses: list of (b, v) with v_j = +-1 the observed sign o_j o'_j. Score over all P with P_j in {I, b_j}."""
    sc = np.zeros(4 ** n)
    for b, v in uses:
        for m in range(1, 2 ** n):
            S = [j for j in range(n) if (m >> (n - 1 - j)) & 1]
            P = [b[j] if j in S else 0 for j in range(n)]
            sc[p_index(P, n)] += np.prod([v[j] for j in S])
    sc = np.abs(sc); sc[0] = -1
    return int(_RNG.choice(np.flatnonzero(sc == sc.max())))


def analyze(out_dir, Ns, B=500):
    man = json.load(open(os.path.join(out_dir, "manifest.json"))); raw = json.load(open(os.path.join(out_dir, "raw.json")))
    n = man["args"]["n"]; hid = man["hidden"]; rng = np.random.default_rng(3); res = {}
    pools = {}
    for r in man["records"]:
        if r["key"] not in raw: continue
        cnt = raw[r["key"]]["counts"]; x = int(rng.choice([int(k) for k, v in cnt.items() for _ in range(v)]))  # one shot
        m = r["meta"]; nq = 2 * n if m["proto"] == "bell" else n
        bits = [(x >> (nq - 1 - q)) & 1 for q in range(nq)]
        if m["proto"] == "bell":
            obs = [(bits[2 * j], bits[2 * j + 1]) for j in range(n)]
        else:
            obs = (m["b"], [(1 - 2 * m["o"][j]) * (1 - 2 * bits[j]) for j in range(n)])
        pools.setdefault((m["proto"], m["store"], m["h"]), []).append(obs)
    for (proto, st, h), pool in sorted(pools.items()):
        target = p_index(hid[h][0], n)
        for N in Ns:
            ok = []
            for rep in range(4):                                       # 4 random orderings, non-overlapping blocks in each
                perm = rng.permutation(len(pool))
                for k in range(len(pool) // N):
                    blk = [pool[i] for i in perm[k * N:(k + 1) * N]]
                    if proto == "bell":
                        ok.append(decode_bell(np.array(blk), n) == target)
                    else:
                        ok.append(decode_product(blk, n) == target)
            res.setdefault((proto, st), {}).setdefault(N, []).append(np.mean(ok) if ok else np.nan)
    out = {}
    for (proto, st), d in res.items():
        line = f"{proto:7s} store={st:3d}:"
        for N, v in d.items():
            v = np.array(v); v = v[~np.isnan(v)]
            if not len(v): continue
            bs = [np.mean(rng.choice(v, len(v))) for _ in range(B)]
            out[f"{proto}_st{st}_N{N}"] = dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), nP=len(v))
            line += f"  N={N}: {v.mean():.2f} [{np.percentile(bs, 2.5):.2f},{np.percentile(bs, 97.5):.2f}]"
        print(line)
    json.dump(out, open(os.path.join(out_dir, "success.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proto", choices=["bell", "product"], required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--store", default="0,256", help="echo pairs of storage (bell only)")
    ap.add_argument("--nP", type=int, default=15); ap.add_argument("--pool", type=int, default=256)
    ap.add_argument("--shots", type=int, default=1, help="one shot per circuit = one channel use (only one shot is used)")
    ap.add_argument("--batch", type=int, default=50); ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--mode", choices=["dryrun", "origin"], default="dryrun"); ap.add_argument("--tag", default="_a2")
    ap.add_argument("--analyze", action="store_true"); ap.add_argument("--Ns", default="2,4,8,16,32,64,128,256")
    ap.add_argument("--nowait", action="store_true"); ap.add_argument("--drop", default="")
    a = ap.parse_args()
    out_dir = os.path.join(DATA, f"A2_{a.proto}_n{a.n}_{a.mode}{a.tag}")
    if a.analyze:
        analyze(out_dir, [int(x) for x in a.Ns.split(",")]); return
    phys, hid, recs = build(a)
    np.random.default_rng(a.seed + 7).shuffle(recs)
    os.makedirs(out_dir, exist_ok=True)
    man_f, raw_f, jobs_f = (os.path.join(out_dir, f) for f in ("manifest.json", "raw.json", "jobs.json"))
    raw = json.load(open(raw_f)) if os.path.exists(raw_f) else {}
    jobs = json.load(open(jobs_f)) if os.path.exists(jobs_f) else {}
    json.dump(dict(mode=a.mode, backend=BACKEND, physical=phys, hidden=hid, args=vars(a),
                   records=[{k: v for k, v in r.items() if k != "ops"} for r in recs]), open(man_f, "w"))
    print(f"A2 {a.proto} n={a.n} [{a.mode}]: {len(recs)} circuits x {a.shots} shot(s) on qubits {phys}", flush=True)
    runner = OriginRunner(phys, backend=BACKEND) if a.mode == "origin" else DryRunner([0.02] * len(phys))
    for jid in [x for x in a.drop.split(",") if x]:
        jobs.pop(jid, None)
    pending = {k for j in jobs.values() for k in j["keys"]}
    todo = [r for r in recs if r["key"] not in raw and r["key"] not in pending]
    queue = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    while queue:
        part = queue.pop(0)
        try:
            jid = runner.submit(part, a.shots)
        except Exception as e:
            if len(part) <= 5:
                print(f"  submission failed ({e}); stopping. Run the same command later: it resumes."); break
            print(f"  submission of {len(part)} circuits failed ({e}); splitting", flush=True)
            queue[:0] = [part[:len(part) // 2], part[len(part) // 2:]]; continue
        jobs[jid] = dict(keys=[r["key"] for r in part], shots=a.shots, submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(jobs, open(jobs_f, "w"), indent=1); print(f"  submitted {jid}: {len(part)} circuits", flush=True)
    bykey = {r["key"]: r for r in recs}
    for jid, j in list(jobs.items()):
        if all(k in raw for k in j["keys"]): continue
        if hasattr(runner, "n_expected"): runner.n_expected[jid], runner.shots_of[jid] = len(j["keys"]), j["shots"]
        if a.nowait and hasattr(runner, "status"):
            st = runner.status(jid)
            if st not in ("FINISHED", "FAILED"):
                try:
                    n_ = len(runner.qc.QCloudJob(jid).result().get_counts_list() or [])
                except Exception:
                    n_ = 0
                if n_ == len(j["keys"]): st = "FINISHED"
            if st not in ("FINISHED", "FAILED"):
                print(f"  {jid}: {st}, not collected yet (--nowait)", flush=True); continue
        try:
            counts, info_ = runner.fetch(jid)
        except JobFailed as e:
            print(f"  {e}; re-submitted on the next call", flush=True); jobs.pop(jid); continue
        for k, c in zip(j["keys"], counts):
            raw[k] = dict(counts=counts_to_logical(c, bykey[k]["nq"]), job=jid)
        j.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(raw, open(raw_f, "w")); json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
        print(f"  collected {jid}", flush=True)
    json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
    print(f"done: {len(raw)}/{len(recs)} circuits in {out_dir}")


if __name__ == "__main__":
    main()
