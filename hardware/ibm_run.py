"""IBM runs for the cross-platform experiments (Qiskit Runtime, SamplerV2, job mode; never a session).

Experiments (all on the Bell pairs chosen by ibm_compare.py, read from ibm_calib/<backend>_*.json, newest file):
  life   Lifetime of the advantage under native memory noise. Each pair is prepared in a Bell state, both qubits idle for
         t microseconds under X-pulse echo blocks [tau/4, X, tau/2, X, tau/4] inside a random Pauli frame (twirl), then
         the Bell measurement returns the Pauli error R' = (z, x) per pair. Letter visibilities lam_X = E(-1)^z,
         lam_Z = E(-1)^x, lam_Y = E(-1)^(x+z); nu = (G_X G_Y G_Z)^(1/3) with G = lam^2 (weight-w advantage grows iff
         nu > 1/2) and mu = nu^(3/4) = (G_I G_X G_Y G_Z)^(1/4) (advantage for a uniform P grows iff mu > 1/2).
  a2     Identification of a hidden Pauli P on n system qubits (as hardware/ident.py): one channel use = one shot of a
         parametrized template with fresh parameters, so all uses of one (n, store) share one compiled circuit.
         Hidden channel = Pauli twirl R from the commutant (s=+1) or anticommutant (s=-1) of P, fresh in every use.
         Decoder without noise model: argmax_{P != I} |sum_t chi_P(R'_t)| (Walsh-Hadamard transform).
  loss   Memory with flagged loss (storage ends at loss 1/2, learning later). In every parameter row each memory qubit is lost
         with probability eps: it receives a uniformly random Pauli in every row, which replaces its state by the maximally
         mixed one, and the loss is recorded (flag). G_l = f lam_l(kept)^2 + (1-f) lam_l(lost)^2, f = 1 - eps.
         Predicted without fitting: mu_j(eps) = mu_j(0) (1-eps)^(3/4). All eps are interleaved in one job.
  pilot  Small life + a2 jobs that measure the billed time per shot and project the cost of the full plan.

Budget protection
  * Every submission first checks the ledger (data/IBM_ledger.json): billed seconds of finished jobs + the cap of every
    unfinished job must stay below --budget_min (default 25 minutes). Otherwise the script refuses to submit.
  * Every job gets max_execution_time (seconds of QPU time) = --cap_s; the service cancels a job that exceeds it.
  * Job mode only (no session), so idle time between jobs is never billed.

Credentials from the environment only (QISKIT_IBM_TOKEN, optional QISKIT_IBM_INSTANCE, QISKIT_IBM_CHANNEL), or the
saved account. --dry runs the same templates on a local noisy stabilizer simulator (no account, no machine time).

Examples
  python ibm_run.py pilot --backend ibm_kingston
  python ibm_run.py life  --backend ibm_kingston --pairs 16 --times 0,10,20,30,40 --tau 10 --circ 100 --shots 32
  python ibm_run.py a2    --backend ibm_kingston --n 16 --store 0 --nP 10 --pool 512
  python ibm_run.py collect --backend ibm_kingston          # fetch finished jobs, update the ledger
  python ibm_run.py analyze --tag life                       # or --tag a2_n16
  python ibm_run.py ledger                                   # show billed time
"""
import os, sys, json, glob, time, argparse, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data"))
LEDGER = os.path.join(DATA, "IBM_ledger.json")
PAULI_EULER = {0: (np.pi, np.pi, 0.0), 1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, np.pi), 3: (0.0, np.pi, 0.0)}
# a Pauli (0=I, 1=X, 2=Y, 3=Z) up to phase as rz(a) -> sx -> rz(b) -> sx -> rz(c)   (checked in selftest)


# ------------------------------------------------------------------ service / backend
def service_backend(name, dry):
    if dry:
        return None, None
    from qiskit_ibm_runtime import QiskitRuntimeService
    tok = os.environ.get("QISKIT_IBM_TOKEN")
    if tok:
        svc = QiskitRuntimeService(channel=os.environ.get("QISKIT_IBM_CHANNEL", "ibm_quantum_platform"), token=tok,
                                   instance=os.environ.get("QISKIT_IBM_INSTANCE") or None)
    else:
        svc = QiskitRuntimeService()
    return svc, svc.backend(name)


def load_pairs(backend_name, k):
    files = sorted(glob.glob(os.path.join(HERE, "ibm_calib", f"{backend_name}_*Z.json")))
    if not files:
        sys.exit(f"no ibm_calib/{backend_name}_*.json: run ibm_compare.py first")
    cal = json.load(open(files[-1]))
    pairs = [(c["system"], c["memory"]) for c in cal["pairs"]][:k]
    if len(pairs) < k:
        sys.exit(f"only {len(pairs)} pairs in {files[-1]}")
    return pairs, os.path.basename(files[-1])


# ------------------------------------------------------------------ ledger
def ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {"jobs": {}}


def save_ledger(L):
    os.makedirs(DATA, exist_ok=True)
    json.dump(L, open(LEDGER, "w"), indent=1)


def committed_s(L):
    return sum(j["usage_s"] if j.get("usage_s") is not None else j["cap_s"] for j in L["jobs"].values())


def check_budget(L, add_s, budget_min):
    used = committed_s(L)
    if used + add_s > budget_min * 60:
        sys.exit(f"REFUSED: committed {used/60:.1f} min (billed + caps of unfinished jobs) + this job's cap "
                 f"{add_s/60:.1f} min > budget {budget_min} min. Collect finished jobs first or raise --budget_min.")
    return used


# ------------------------------------------------------------------ circuits (native gates: rz, sx, x, cz, delay)
def build_template(nq_dev, pairs, store_us, tau_us, dt, align, param_R, twirl_store, meas_all=True, param_M=False):
    """Bell pairs -> [hidden-channel Paulis on system qubits] -> [twirled echo storage on all qubits] -> Bell measurement.
    param_R: parametrized Paulis on the system qubits (a2) or None (life). twirl_store: Pauli frame around the storage
    (parametrized). Returns (circuit, parameter list in order, layout dict)."""
    from qiskit import QuantumCircuit, ClassicalRegister
    from qiskit.circuit import Parameter
    n = len(pairs); qc = QuantumCircuit(nq_dev); cr = ClassicalRegister(2 * n, "meas"); qc.add_register(cr)
    params = []

    def H(q):
        qc.rz(np.pi / 2, q); qc.sx(q); qc.rz(np.pi / 2, q)

    made = {}

    def pauli_param(q, tag):
        if tag not in made:                  # the closing frame reuses the parameters of the opening one (same Pauli)
            made[tag] = (Parameter(f"{tag}_a"), Parameter(f"{tag}_b"), Parameter(f"{tag}_c")); params.extend(made[tag])
        a, b, c = made[tag]; qc.rz(a, q); qc.sx(q); qc.rz(b, q); qc.sx(q); qc.rz(c, q)

    for s, m in pairs:                      # Bell state: H(s), CNOT(s->m) = H(m) CZ H(m)
        H(s); H(m); qc.cz(s, m); H(m)
    qc.barrier()
    if param_R:
        for j, (s, m) in enumerate(pairs):
            pauli_param(s, f"R{j}")
        qc.barrier()
    if param_M:                             # injected loss: random Pauli on lost memory qubits, identity on kept ones
        for j, (s, m) in enumerate(pairs):
            pauli_param(m, f"M{j}")
        qc.barrier()
    qs = [q for p in pairs for q in p]
    if twirl_store:
        for q in qs:
            pauli_param(q, f"T{q}")
        qc.barrier()
    if store_us > 0:
        # echo blocks [d/4, X, d/2, X, d/4] of length tau (= d); blk = round(t / tau) blocks.
        # NOTE: runs before 2026-12-23 15:00 used half = tau/2, i.e. blocks of length 2*tau: their storage time is
        # blk * 2 * tau (e.g. t labelled 5 us with tau 5 us = one 10 us block). Use store_actual_us from the manifest.
        blk = max(1, int(round(store_us / tau_us)))
        half = int(round(tau_us * 1e-6 / dt / 4 / align)) * align
        for q in qs:
            for _ in range(blk):
                qc.delay(half, q, unit="dt"); qc.x(q); qc.delay(2 * half, q, unit="dt"); qc.x(q); qc.delay(half, q, unit="dt")
        qc.barrier()
    if twirl_store:
        for q in qs:
            pauli_param(q, f"T{q}")           # same Pauli as the opening frame
        qc.barrier()
    for s, m in pairs:                      # Bell measurement: CNOT(s->m), H(s)
        H(m); qc.cz(s, m); H(m); H(s)
    qc.barrier()
    for j, (s, m) in enumerate(pairs):
        qc.measure(s, cr[2 * j]); qc.measure(m, cr[2 * j + 1])
    return qc, params


def bind_row(params, values_by_tag):
    """values_by_tag: {tag: pauli index}; returns the angle row in the template's parameter order."""
    row = []
    for p in params:
        tag, k = p.name.rsplit("_", 1)
        row.append(PAULI_EULER[values_by_tag[tag]]["abc".index(k)])
    return row


# ------------------------------------------------------------------ hidden operators (as ident.py)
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
        if any(P):
            out.append((P, int(rng.choice([-1, 1]))))
    return out


# ------------------------------------------------------------------ plans
def plan_life(pairs, times, circ, rng):
    """One PUB per idle time: template with twirl parameters, circ parameter rows."""
    pubs = []
    for t in times:
        rows, frames = [], []
        for c in range(circ):
            T = {f"T{q}": int(rng.integers(4)) for p in pairs for q in p}
            vals = dict(T); vals.update({"U" + k[1:]: v for k, v in T.items()})
            rows.append(vals); frames.append(T)
        pubs.append(dict(kind="life", store_us=t, param_R=False, twirl=True, rows=rows, meta=dict(t_us=t)))
    return pubs


def plan_a2(pairs, n, stores, nP, pool, rng):
    hid = hidden_ops(n, nP, 2000 + n)
    pubs = []
    for st in stores:
        rows, meta = [], []
        for h, (P, s) in enumerate(hid):
            for u in range(pool):
                R = draw_R(P, s, rng); vals = {f"R{j}": R[j] for j in range(n)}
                if st > 0:
                    for p in pairs:
                        for q in p:
                            T = int(rng.integers(4)); vals[f"T{q}"] = T; vals[f"U{q}"] = T
                rows.append(vals); meta.append(h)
        pubs.append(dict(kind="a2", store_us=st, param_R=True, twirl=st > 0, rows=rows, meta=dict(h=meta)))
    return hid, pubs


def plan_loss(pairs, epss, circ, rng):
    """One PUB; rows of all loss probabilities in random order (interleaved). Flags are kept in the manifest."""
    n = len(pairs); plan = [(e, i) for e in epss for i in range(circ)]; rng.shuffle(plan)
    rows, eps, lost = [], [], []
    for e, _ in plan:
        L = rng.random(n) < float(e)
        vals = {f"M{j}": int(rng.integers(4)) if L[j] else 0 for j in range(n)}
        vals.update({f"T{q}": int(rng.integers(4)) for p in pairs for q in p})
        rows.append(vals); eps.append(float(e)); lost.append([int(v) for v in L])
    return [dict(kind="loss", store_us=0.0, param_R=False, param_M=True, twirl=True, rows=rows, meta=dict(eps=eps, lost=lost))]


# ------------------------------------------------------------------ run
def compile_pubs(pubs, pairs, backend, nq_dev, tau_us, dt, align):
    from qiskit import transpile
    out = []
    for pb in pubs:
        qc, params = build_template(nq_dev, pairs, pb["store_us"], tau_us, dt, align, pb["param_R"], pb["twirl"],
                                    param_M=pb.get("param_M", False))
        if backend is not None:
            qc = transpile(qc, backend=backend, optimization_level=0, initial_layout=list(range(nq_dev)),
                           layout_method="trivial", routing_method="none")
        # parameter order after transpile (sorted by name in Qiskit); bind in that order
        params = list(qc.parameters)
        vals = np.array([bind_row(params, r) for r in pb["rows"]]) if params else None
        out.append((qc, params, vals))
    return out


def submit(a, kind, pubs, pairs, extra):
    svc, backend = service_backend(a.backend, a.dry)
    nq_dev = backend.num_qubits if backend is not None else max(q for p in pairs for q in p) + 1
    dt = backend.target.dt if backend is not None else 4e-9
    align = 16
    tag = a.tag or (kind if kind in ("life", "loss") else f"a2_n{a.n}")
    d = os.path.join(DATA, f"IBM_{a.backend}_{tag}" + ("_dry" if a.dry else ""))
    os.makedirs(d, exist_ok=True)
    comp = compile_pubs(pubs, pairs, backend, nq_dev, a.tau, dt, align)
    xdur = 0.0
    if backend is not None:
        try:
            xdur = backend.target["x"][(pairs[0][1],)].duration or 0.0
        except Exception:
            xdur = 0.0
    half = int(round(a.tau * 1e-6 / dt / 4 / align)) * align
    for pb in pubs:
        blk = max(1, int(round(pb["store_us"] / a.tau))) if pb["store_us"] > 0 else 0
        pb["meta"]["store_actual_us"] = blk * (4 * half * dt + 2 * xdur) * 1e6
    nshots = sum((len(pb["rows"])) * a.shots for pb in pubs)
    print(f"{kind}: {len(pubs)} PUBs, {sum(len(pb['rows']) for pb in pubs)} parameter rows, {nshots} shots, "
          f"depth {[c[0].depth() for c in comp]}", flush=True)
    man = dict(kind=kind, backend=a.backend, pairs=pairs, shots=a.shots, tau_us=a.tau, extra=extra,
               pubs=[dict(store_us=pb["store_us"], meta=pb["meta"], rows=pb["rows"]) for pb in pubs])
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"))
    if a.dry:
        res = run_dry(comp, a.shots, pairs)
        json.dump({"dry": {"bits": res}}, open(os.path.join(d, "raw.json"), "w"))
        print(f"dry run done -> {d}"); return
    from qiskit_ibm_runtime import SamplerV2
    L = ledger(); used = check_budget(L, a.cap_s, a.budget_min)
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = a.shots
    sampler.options.max_execution_time = int(a.cap_s)
    try:
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = False; sampler.options.twirling.enable_measure = False
    except Exception:
        pass
    job = sampler.run([(c, v) if v is not None else (c,) for c, _, v in comp])
    jid = job.job_id()
    L["jobs"][jid] = dict(dir=d, kind=kind, submitted=time.strftime("%Y-%m-%d %H:%M:%S"), cap_s=a.cap_s, usage_s=None,
                          backend=a.backend, shots=nshots)
    save_ledger(L)
    json.dump({"job": jid}, open(os.path.join(d, "jobs.json"), "w"))
    print(f"submitted {jid}  (committed before: {used/60:.2f} min, cap of this job {a.cap_s/60:.1f} min)")


def unpack(bitarray):
    """BitArray (rows, shots) -> int array (rows, shots, nbits), column k = classical bit k."""
    arr = np.asarray(bitarray.array)                       # (..., shots, nbytes), big-endian bytes
    bits = np.unpackbits(arr, axis=-1, bitorder="big")[..., ::-1][..., :bitarray.num_bits]
    return bits


def collect(a):
    L = ledger()
    svc, _ = service_backend(a.backend, False)
    for jid, j in L["jobs"].items():
        if j.get("usage_s") is not None and j.get("collected"):
            continue
        job = svc.job(jid); st = str(job.status())
        print(f"{jid}: {st}")
        if st in ("DONE", "JobStatus.DONE"):
            res = job.result(); out = []
            for pr in res:
                out.append(unpack(pr.data.meas).tolist())
            json.dump({jid: {"bits": out}}, open(os.path.join(j["dir"], "raw.json"), "w"))
            try:
                j["usage_s"] = float(job.usage())
            except Exception:
                j["usage_s"] = float(job.metrics()["usage"]["quantum_seconds"])
            j["collected"] = True
            print(f"  collected, billed {j['usage_s']:.0f} s ({j['usage_s']/max(1,j['shots'])*1e3:.3f} ms/shot)")
        elif st in ("ERROR", "CANCELLED", "JobStatus.ERROR", "JobStatus.CANCELLED"):
            try:
                j["usage_s"] = float(job.usage())
            except Exception:
                j["usage_s"] = 0.0
            j["collected"] = True; print(f"  {st}: {job.error_message() if hasattr(job,'error_message') else ''}")
    save_ledger(L); show_ledger(a)


def show_ledger(a):
    L = ledger(); billed = sum(j["usage_s"] or 0 for j in L["jobs"].values())
    pend = sum(j["cap_s"] for j in L["jobs"].values() if j.get("usage_s") is None)
    print(f"ledger: {len(L['jobs'])} jobs, billed {billed/60:.2f} min, caps of unfinished jobs {pend/60:.1f} min, "
          f"budget {a.budget_min} min")


# ------------------------------------------------------------------ dry run (local noisy stabilizer simulation)
def run_dry(comp, shots, pairs):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    qs = sorted({q for p in pairs for q in p}); idx = {q: i for i, q in enumerate(qs)}
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(2e-3, 1), ["x"])          # stands in for idle/echo noise
    nm.add_all_qubit_quantum_error(depolarizing_error(5e-4, 1), ["sx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(3e-3, 2), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[0.99, 0.01], [0.01, 0.99]]))
    sim = AerSimulator(method="stabilizer", noise_model=nm)
    out = []
    for qc, params, vals in comp:
        small = QuantumCircuit(len(qs), qc.num_clbits)                    # compact copy on the active qubits
        for ins in qc.data:
            if ins.operation.name in ("delay", "barrier"):
                continue
            small.append(ins.operation, [idx[qc.find_bit(q).index] for q in ins.qubits],
                         [qc.find_bit(c).index for c in ins.clbits])
        rows = vals if vals is not None else [None]
        bl = []
        for r in rows:
            c = small.assign_parameters(dict(zip(params, r))) if r is not None else small
            mem = sim.run(c, shots=shots, memory=True).result().get_memory()
            bl.append([[int(b) for b in s.replace(" ", "")[::-1]] for s in mem])
        out.append(bl)
    return out


# ------------------------------------------------------------------ decoder (same as ident.py)
_RNG = np.random.default_rng(12345)


def wht(h):
    """In-place float32 Walsh-Hadamard transform (exact for integer histograms up to 2^24 per entry)."""
    a = h.astype(np.float32); step = 1; D = len(a)
    while step < D:
        v = a.reshape(-1, 2, step); x = v[:, 0].copy(); v[:, 0] += v[:, 1]; v[:, 1] = x - v[:, 1]; step *= 2
    return a


def p_index(P, n):
    P = np.asarray(P); w = 2 ** np.arange(n)[::-1]
    return int((((P == 1) | (P == 2)).astype(int) @ w) * 2 ** n + (((P == 2) | (P == 3)).astype(int) @ w))


def decode_bell(zx, n):
    """zx: (N, n, 2) array of (z, x) bits of R' per site. Index of P_hat (x_P, z_P bits); ties broken at random."""
    w = 2 ** np.arange(n)[::-1]
    idx = (zx[:, :, 0] @ w) * 2 ** n + (zx[:, :, 1] @ w)
    h = np.bincount(idx, minlength=4 ** n); a = wht(h); np.abs(a, out=a); a[0] = -1
    return int(_RNG.choice(np.flatnonzero(a == a.max())))


def gf2_kernel(D):
    """Kernel basis (rows) of a GF(2) matrix D (m x k, uint8)."""
    D = D.copy() % 2; m, k = D.shape; piv = []; r = 0
    for c in range(k):
        rows = np.flatnonzero(D[r:, c]) + r if r < m else []
        if len(rows) == 0:
            continue
        p = rows[0]; D[[r, p]] = D[[p, r]]
        others = np.flatnonzero(D[:, c]); others = others[others != r]
        D[others] ^= D[r]; piv.append(c); r += 1
        if r == m:
            break
    free = [c for c in range(k) if c not in piv]; basis = []
    for f in free:
        v = np.zeros(k, np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = D[i, f]
        basis.append(v)
    return np.array(basis, np.uint8).reshape(-1, k)


def decode_bell_ransac(zx, n, rng, trials=10000, extra=2, kmax=4):
    """Scalable version of decode_bell for large n (no 4^n table). Without noise every use satisfies the affine GF(2)
    constraint chi_P(R'_t) = s, so P lies in the kernel of the differences of the symplectic duals of the R'_t.
    Repeatedly solve that system on random subsets of 2n + extra uses, score every kernel candidate exactly by
    |sum_t chi_P(R'_t)| over ALL uses, and return the best candidate (the WHT argmax whenever it is among them)."""
    if len(zx) < 2 * n:                    # fewer uses than unknowns: P is not determined, nothing to search
        return -1
    N = len(zx); W = np.concatenate([zx[:, :, 0], zx[:, :, 1]], 1).astype(np.uint8)     # dual of R': (z_R, x_R)
    m = min(N, 2 * n + extra); best, bs = None, -1.0
    seen = set(); thr = 1.25 * math.sqrt(2 * N * math.log(4 ** n))   # well above the largest score of a wrong P
    for it in range(trials):
        if bs >= thr and it >= 200:
            break
        S = rng.choice(N, size=m, replace=False); D = W[S[1:]] ^ W[S[0]]
        K = gf2_kernel(D)
        if len(K) == 0 or len(K) > kmax:
            continue
        for c in range(1, 2 ** len(K)):
            v = np.zeros(2 * n, np.uint8)
            for i in range(len(K)):
                if (c >> i) & 1:
                    v ^= K[i]
            key = v.tobytes()
            if key in seen:
                continue
            seen.add(key)
            sc = abs(np.sum(1 - 2 * ((W.astype(np.int64) @ v.astype(np.int64)) % 2)))
            if sc > bs:
                bs, best = sc, v
    if best is None:
        return -1
    w = 2 ** np.arange(n)[::-1]
    return int((best[:n] @ w) * 2 ** n + (best[n:] @ w))       # (x_P, z_P) index, as p_index


_PAR = None


def _parity16():
    global _PAR
    if _PAR is None:
        v = np.arange(1 << 16, dtype=np.uint32); p = np.zeros_like(v)
        while v.any():
            p ^= v & 1; v >>= 1
        _PAR = p.astype(np.int8)
    return _PAR


def decode_bell_mitm(zx, n, rng, block=1024):
    """Exact argmax_{P != I} |sum_t chi_P(R'_t)| for n up to 16 without a 4^n table (same result as decode_bell).
    Split the sites into halves A (first nA) and B; chi_P = chi_{P_A} chi_{P_B}, so the scores of all P form the
    matrix S = M_A M_B with M_A[P_A, t] = chi_{P_A}(R'_t|A), M_B[t, P_B] = chi_{P_B}(R'_t|B), computed in row blocks."""
    par = _parity16(); N = len(zx); nA = n // 2; nB = n - nA
    def duals(lo, hi):
        k = hi - lo; w = 2 ** np.arange(k)[::-1]
        zr = zx[:, lo:hi, 0] @ w; xr = zx[:, lo:hi, 1] @ w
        return ((zr << k) | xr).astype(np.uint32)            # pairs with u = (x_P << k) | z_P
    dA, dB = duals(0, nA), duals(nA, n)
    uA = np.arange(4 ** nA, dtype=np.uint32); uB = np.arange(4 ** nB, dtype=np.uint32)
    MB = (1 - 2 * par[dB[:, None] & uB[None, :]]).astype(np.float32)            # (N, 4^nB)
    best, arg = -1.0, []
    for i in range(0, len(uA), block):
        MA = (1 - 2 * par[uA[i:i + block, None] & dA[None, :]]).astype(np.float32)   # (blk, N)
        S = MA @ MB; np.abs(S, out=S)
        if i == 0:
            S[0, 0] = -1                                                           # P = identity
        m = S.max()
        if m > best:
            best = m; arg = [(i + r, c) for r, c in zip(*np.nonzero(S == m))]
        elif m == best:
            arg += [(i + r, c) for r, c in zip(*np.nonzero(S == m))]
    a_, b_ = arg[int(rng.integers(len(arg)))]
    xA, zA = a_ >> nA, a_ & ((1 << nA) - 1); xB, zB = b_ >> nB, b_ & ((1 << nB) - 1)
    return int(((xA << nB) | xB) * 2 ** n + ((zA << nB) | zB))


# ------------------------------------------------------------------ analysis
def load_bits(d):
    raw = json.load(open(os.path.join(d, "raw.json"))); k = list(raw)[0]
    return [np.array(b) for b in raw[k]["bits"]]


def analyze(a):
    ds = sorted(glob.glob(os.path.join(DATA, f"IBM_*_{a.tag}")) + glob.glob(os.path.join(DATA, f"IBM_*_{a.tag}_dry")))
    if not ds:
        sys.exit("no data folder for tag " + a.tag)
    d = ds[-1]; man = json.load(open(os.path.join(d, "manifest.json"))); bits = load_bits(d); n = len(man["pairs"])
    print(f"{d}: {man['kind']} on {n} pairs {man['pairs']}")
    if man["kind"] == "loss":
        analyze_loss(a, d, man, bits[0]); return
    if man["kind"] == "life":
        res = []
        for pb, B in zip(man["pubs"], bits):                     # B: (rows, shots, 2n)
            z, x = B[..., 0::2], B[..., 1::2]
            lam = {"X": (1 - 2 * z).mean((0, 1)), "Z": (1 - 2 * x).mean((0, 1)), "Y": (1 - 2 * (x ^ z)).mean((0, 1))}
            nu = np.exp(np.mean([np.log(np.maximum(lam[l] ** 2, 1e-12)) for l in "XYZ"], 0))
            S = lam["X"] ** 2 + lam["Y"] ** 2 + lam["Z"] ** 2
            res.append(dict(t_us=pb["store_us"], lam={l: lam[l].tolist() for l in lam}, nu=nu.tolist(), sumlam2=S.tolist()))
            mu = nu ** 0.75                                   # mu = (G_I G_X G_Y G_Z)^(1/4) with G_I = 1
            res[-1]["mu"] = mu.tolist()
            print(f"t={pb['meta'].get('store_actual_us', float('nan')):6.2f} us (requested {pb['store_us']:g}): "
                  f"median mu {np.median(mu):.3f}, mu>1/2 on {(mu > 0.5).sum()}/{n} pairs, median sum lam^2 {np.median(S):.3f}")
        json.dump(res, open(os.path.join(d, "summary.json"), "w"), indent=1)
    else:
        hid = hidden_ops(n, man["extra"]["nP"], 2000 + n); rng = np.random.default_rng(3); Ns = [int(x) for x in a.Ns.split(",")]
        out = {}
        for pb, B in zip(man["pubs"], bits):
            if a.only_store is not None and abs(pb["store_us"] - a.only_store) > 1e-9:
                continue
            hs = np.array(pb["meta"]["h"]); obs = np.stack([B[:, 0, 0::2], B[:, 0, 1::2]], -1)   # one shot per use
            line = f"store {pb['meta'].get('store_actual_us', float('nan')):6.2f} us (requested {pb['store_us']:g}):"
            for N in Ns:
                print(f"  decoding store {pb['store_us']:.0f} us, N = {N} ...", flush=True)
                ok = []
                for h, (P, s) in enumerate(hid):
                    pool = obs[hs == h]; target = p_index(P, n)
                    for rep in range(4 if n <= 10 else 1):
                        perm = rng.permutation(len(pool))
                        for k in range(min(len(pool) // N, a.maxblocks)):
                            blk = pool[perm[k * N:(k + 1) * N]]
                            ok.append((decode_bell(blk, n) if n <= a.wht_max else decode_bell_mitm(blk, n, rng)) == target)
                out.setdefault(pb["store_us"], {})[N] = float(np.mean(ok)) if ok else float("nan")
                line += f"  N={N}: {out[pb['store_us']][N]:.2f}"
            print(line)
        json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)


def loss_stats(Z, X, lost, idx):
    """Z, X: row means of (-1)^z, (-1)^x and Y: of (-1)^(x+z), shape (rows, n) (packed in Z = [Z, X, Y])."""
    K = 1 - lost[idx]; w = np.stack([a_[idx] for a_ in Z])                      # (3, rows, n)
    kept = (w * K).sum(1) / np.maximum(K.sum(0), 1); L = 1 - K
    gone = (w * L).sum(1) / np.maximum(L.sum(0), 1)
    return kept, gone, K.mean(0)


def analyze_loss(a, d, man, B, nboot=1000):
    """Per-site factors with known loss flags, joint advantage from per-row products, parameter-free prediction."""
    m = man["pubs"][0]["meta"]; eps = np.array(m["eps"]); lost = np.array(m["lost"]); n = lost.shape[1]
    z, x = B[..., 0::2].astype(int), B[..., 1::2].astype(int); shots = B.shape[1]
    s3 = np.stack([1 - 2 * z, 1 - 2 * (x ^ z), 1 - 2 * x])                      # letters X, Y, Z: (3, rows, shots, n)
    M = s3.mean(2); rng = np.random.default_rng(11); res = []; ref = None
    def mus(idx, e):
        kept, gone, f = loss_stats(M, None, lost, idx)
        # nominal loss probability; unbiased squares (row-level variance subtracted)
        nk = np.maximum((1 - lost[idx]).sum(0), 2); vk = (((M[:, idx] - kept[:, None]) ** 2) * (1 - lost[idx])).sum(1) / (nk * (nk - 1))
        G = (1 - e) * np.maximum(kept ** 2 - vk, 1e-9)
        return np.exp(np.log(G).sum(0) / 4), kept, gone
    for e in sorted(set(eps)):
        idx = np.flatnonzero(eps == e); mu, kept, gone = mus(idx, e)
        bs = np.array([np.log2(2 * mus(rng.choice(idx, len(idx)), e)[0]).mean() for _ in range(nboot)])
        if ref is None: ref = mu.copy()                                         # smallest eps: must be 0
        pred = ref * (1 - e) ** .75
        F = .5 + (1 - e) * np.abs(kept).sum(0) / 6                              # average fidelity of a stored qubit, no code
        # joint: random letter string per draw on w sites, all non-identity sites kept (flags), product of outcomes in the same shot
        joint = {}
        for w in range(1, n + 1):
            vals = []
            for _ in range(200):
                S = rng.choice(n, w, replace=False); let = rng.integers(4, size=w); act = S[let > 0]; l = let[let > 0] - 1
                if len(act) == 0: vals.append(0.0); continue
                ok = idx[(lost[idx][:, act] == 0).all(1)]
                if len(ok) < 30: vals.append(np.nan); continue
                pr = np.ones((len(ok), shots))
                for j, q in zip(l, act): pr = pr * s3[j, ok, :, q].reshape(len(ok), shots)
                r = pr.mean(1); g = r.mean() ** 2 - r.var(ddof=1) / len(ok)
                sg = np.sign(np.prod([kept[j, q] for j, q in zip(l, act)])) * r.mean()
                vals.append(np.log2(max(sg, 1e-6) ** 2 * (1 - e) ** len(act)) if sg > 3 * r.std(ddof=1) / len(ok) ** .5 else np.nan)
            joint[w] = (w + float(np.mean(vals))) if np.isfinite(vals).all() else None
        r = dict(eps=float(e), rows=len(idx), slope=float(np.log2(2 * mu).mean()), ci=[float(v) for v in np.percentile(bs, [2.5, 97.5])],
                 slope_pred=float(np.log2(2 * pred).mean()), mu=mu.tolist(), lam_kept=kept.tolist(), lam_lost=gone.tolist(),
                 fidelity_uncoded=F.tolist(), n_above=int((mu > .5).sum()), log2A_joint=joint)
        res.append(r); jt = {k: v for k, v in joint.items() if v is not None}; kmax = max(jt) if jt else 0
        print(f"loss {e:.2f} ({len(idx)} rows): growth {r['slope']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] bits/site, predicted {r['slope_pred']:+.4f}; "
              f"mu>1/2 on {r['n_above']}/{n}; stored-qubit fidelity {np.mean(F):.3f}; |lam| on lost sites {np.abs(gone).mean():.3f}; "
              f"joint log2A({kmax}) = {jt.get(kmax, float('nan')):+.2f}")
    json.dump(res, open(os.path.join(d, "summary.json"), "w"), indent=1)


# ------------------------------------------------------------------ self test of the Pauli parametrization
def selftest():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator, Pauli
    for k, lab in zip(range(4), "IXYZ"):
        a_, b_, c_ = PAULI_EULER[k]; qc = QuantumCircuit(1); qc.rz(a_, 0); qc.sx(0); qc.rz(b_, 0); qc.sx(0); qc.rz(c_, 0)
        U = Operator(qc).data; P = Pauli(lab).to_matrix(); ph = np.trace(P.conj().T @ U) / 2
        assert abs(abs(ph) - 1) < 1e-9, lab
    print("selftest: Pauli parametrization OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pilot", "life", "a2", "loss", "collect", "analyze", "ledger", "selftest"])
    ap.add_argument("--backend", default="ibm_kingston"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pairs", type=int, default=16); ap.add_argument("--times", default="0,5,10,15,20,30,45,70")
    ap.add_argument("--tau", type=float, default=10.0, help="echo block length in us (two X pulses per block)")
    ap.add_argument("--circ", type=int, default=100); ap.add_argument("--shots", type=int, default=32)
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--store", default="0")
    ap.add_argument("--nP", type=int, default=10); ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--eps", default="0,0.3,0.45,0.5,0.55,0.6,0.7", help="loss probabilities (first must be 0)")
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--tag", default="")
    ap.add_argument("--cap_s", type=float, default=300, help="max_execution_time per job (QPU seconds)")
    ap.add_argument("--budget_min", type=float, default=25.0); ap.add_argument("--Ns", default="16,32,64,128,256,512")
    ap.add_argument("--only_store", type=float, default=None, help="analyze one storage time only")
    ap.add_argument("--maxblocks", type=int, default=1000, help="at most this many blocks per hidden operator and N")
    ap.add_argument("--wht_max", type=int, default=12, help="largest n decoded by the 4^n transform; above (n <= 16): exact split-half search, same argmax")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    if a.cmd == "selftest":
        selftest(); return
    if a.cmd == "ledger":
        show_ledger(a); return
    if a.cmd == "collect":
        collect(a); return
    if a.cmd == "analyze":
        analyze(a); return
    if a.cmd == "pilot":
        pairs, src = load_pairs(a.backend, 4)
        a.tag = a.tag or "pilot"; a.cap_s = min(a.cap_s, 120); a.shots = 32
        pubs = plan_life(pairs, [0, 200], 20, rng)
        submit(a, "life", pubs, pairs, dict(calib=src, pilot=True))
        a.shots = 1; a.n = 4; a.tag = "pilot_a2"
        hid, pubs = plan_a2(pairs, 4, [0], 2, 100, rng)
        submit(a, "a2", pubs, pairs, dict(calib=src, nP=2, pool=100, pilot=True)); return
    if a.cmd == "life":
        pairs, src = load_pairs(a.backend, a.pairs)
        pubs = plan_life(pairs, [float(x) for x in a.times.split(",")], a.circ, rng)
        submit(a, "life", pubs, pairs, dict(calib=src)); return
    if a.cmd == "loss":
        pairs, src = load_pairs(a.backend, a.pairs); epss = [float(x) for x in a.eps.split(",")]
        if min(epss) != 0: sys.exit("--eps must contain 0 (reference for the prediction)")
        submit(a, "loss", plan_loss(pairs, epss, a.circ, rng), pairs, dict(calib=src, eps=epss)); return
    if a.cmd == "a2":
        pairs, src = load_pairs(a.backend, a.n); a.shots = 1
        hid, pubs = plan_a2(pairs, a.n, [float(x) for x in a.store.split(",")], a.nP, a.pool, rng)
        submit(a, "a2", pubs, pairs, dict(calib=src, nP=a.nP, pool=a.pool, hidden=hid)); return


if __name__ == "__main__":
    main()
