# -*- coding: utf-8 -*-
"""P1: characterize the idle (memory) channel of single qubits on Wukong 180 under echo pulse trains.

Each selected qubit (non-adjacent, good readout) independently draws a basis b in {X,Y,Z}, a sign s and a Pauli
twirl frame R in every circuit; it is prepared in the s-eigenstate of b, R is applied, then N echo pairs
[X, BARRIER, X, BARRIER] (the cloud has no delay instruction; the BARRIERs keep the pulses), R again, and the
inverse basis rotation; all qubits are measured. lambda_b(N) is the mean of (-1)^bit over circuits with that b.
The twirl makes the idle channel Pauli. Runs are resumable like run.py.

Examples
  python idle_char.py --mode dryrun --tag _p1
  python idle_char.py --mode origin --tag _p1           (needs ORIGIN_API_KEY in the environment)
  python idle_char.py --analyze --tag _p1
"""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from circuits import counts_to_logical
from cloud import BACKEND, JobFailed, DryRunner, OriginRunner
DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data"))
PREP = {"X": ("RY", np.pi / 2), "Y": ("RX", -np.pi / 2), "Z": None}          # |0>,|1> -> |+-b>
UNPREP = {"X": ("RY", -np.pi / 2), "Y": ("RX", np.pi / 2), "Z": None}
PAULI = {0: [], 1: [("X", ())], 2: [("RZ", (np.pi,)), ("X", ())], 3: [("RZ", (np.pi,))]}


def select_qubits(chip, n, ro_min, t1_min):
    single = {int(s["qubit"]): s for s in chip["single_qubits"] if s.get("t1") is not None}
    adj = {}
    for c in chip["double_qubits"]:
        a, b = c["qubits"]; adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    cand = [q for q, s in single.items() if (s["readout_fidelity"] or 0) >= ro_min and s["t1"] >= t1_min]
    cand.sort(key=lambda q: -(single[q]["readout_fidelity"] + 0.002 * min(single[q]["t1"], 80)))
    chosen = []
    for q in cand:
        if all(q not in adj.get(p, ()) for p in chosen):
            chosen.append(q)
        if len(chosen) == n:
            break
    return chosen, {q: single[q] for q in chosen}


def build(qubits, Ns, circ, rng):
    nq = len(qubits); recs = []
    for N in Ns:
        for c in range(circ):
            ops, meta = [], []
            for i in range(nq):
                b = "XYZ"[rng.integers(3)]; s = int(rng.integers(2)); R = int(rng.integers(4))
                if s: ops.append(("X", (i,), ()))
                if PREP[b]: ops.append((PREP[b][0], (i,), (PREP[b][1],)))
                ops += [(g, (i,), p) for g, p in PAULI[R]]
                ops.append(("BARRIER", (i,), ()))
                for _ in range(N):
                    ops += [("X", (i,), ()), ("BARRIER", (i,), ()), ("X", (i,), ()), ("BARRIER", (i,), ())]
                ops += [(g, (i,), p) for g, p in PAULI[R]]
                if UNPREP[b]: ops.append((UNPREP[b][0], (i,), (UNPREP[b][1],)))
                meta.append((b, s, R))
            recs.append(dict(key=f"N{N}_c{c}", nq=nq, ops=ops, N=N, frames=meta, meta=dict(blocks=[[i] for i in range(nq)])))
    return recs


def analyze(out_dir):
    man = json.load(open(os.path.join(out_dir, "manifest.json"))); raw = json.load(open(os.path.join(out_dir, "raw.json")))
    phys = man["layout"]["physical"]; nq = len(phys); Ns = sorted(set(r["N"] for r in man["records"]))
    acc = {(q, b, N): [0.0, 0] for q in range(nq) for b in "XYZ" for N in Ns}
    for r in man["records"]:
        if r["key"] not in raw: continue
        cnt = raw[r["key"]]["counts"]; tot = sum(cnt.values())
        for i, (b, s, R) in enumerate(r["frames"]):
            e = 0.0
            for idx, v in cnt.items():
                bit = (int(idx) >> (nq - 1 - i)) & 1
                e += v * (1 - 2 * (bit ^ s))
            acc[(i, b, r["N"])][0] += e; acc[(i, b, r["N"])][1] += tot
    res = {}
    for i, q in enumerate(phys):
        res[q] = {b: [acc[(i, b, N)][0] / acc[(i, b, N)][1] if acc[(i, b, N)][1] else float("nan") for N in Ns] for b in "XYZ"}
    json.dump(dict(Ns=Ns, physical=phys, lam=res), open(os.path.join(out_dir, "lambda.json"), "w"), indent=1)
    print("N:", Ns)
    for q in phys:
        l = res[q]; S = [l["X"][k] ** 2 + l["Y"][k] ** 2 + l["Z"][k] ** 2 for k in range(len(Ns))]
        print(f"q{q:3d}  lamX " + " ".join(f"{v:+.2f}" for v in l["X"]) + " | lamZ " + " ".join(f"{v:+.2f}" for v in l["Z"])
              + " | sum " + " ".join(f"{v:.2f}" for v in S))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["dryrun", "origin"], default="dryrun"); ap.add_argument("--tag", default="_p1")
    ap.add_argument("--n_qubits", type=int, default=30); ap.add_argument("--ro_min", type=float, default=0.95)
    ap.add_argument("--t1_min", type=float, default=25.0); ap.add_argument("--Ns", default="0,2,4,8,16,32,64,128,256")
    ap.add_argument("--circ", type=int, default=60); ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--batch", type=int, default=100); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--chip", required=False, default=os.path.join(DATA, "chip_WK_C180_3.json")); ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--qubits", default="", help="comma-separated physical qubits (overrides the automatic selection)")
    ap.add_argument("--nowait", action="store_true", help="collect only jobs that are already finished; do not wait for the others")
    ap.add_argument("--drop", default="", help="comma-separated job ids to forget; their circuits are submitted again in this call")
    a = ap.parse_args()
    out_dir = os.path.join(DATA, f"IDLE_{a.mode}{a.tag}")
    if a.analyze:
        analyze(out_dir); return
    chip = json.load(open(a.chip)); qubits, info = select_qubits(chip, a.n_qubits, a.ro_min, a.t1_min)
    if a.qubits:
        single = {int(x["qubit"]): x for x in chip["single_qubits"]}
        qubits = [int(x) for x in a.qubits.split(",")]; info = {q: single[q] for q in qubits}
    rng = np.random.default_rng(a.seed); recs = build(qubits, [int(x) for x in a.Ns.split(",")], a.circ, rng)
    np.random.default_rng(a.seed + 7).shuffle(recs)
    os.makedirs(out_dir, exist_ok=True)
    man_f, raw_f, jobs_f = (os.path.join(out_dir, f) for f in ("manifest.json", "raw.json", "jobs.json"))
    raw = json.load(open(raw_f)) if os.path.exists(raw_f) else {}
    jobs = json.load(open(jobs_f)) if os.path.exists(jobs_f) else {}
    json.dump(dict(mode=a.mode, backend=BACKEND, layout=dict(physical=qubits), chip=a.chip, chip_fetched=chip.get("fetched"), qubit_info=info,
                   args=vars(a), records=[{k: v for k, v in r.items() if k != "ops"} for r in recs]), open(man_f, "w"), indent=1)
    print(f"IDLE [{a.mode}]: {len(recs)} circuits x {a.shots} shots on {len(qubits)} qubits {qubits}", flush=True)
    runner = OriginRunner(qubits, backend=BACKEND) if a.mode == "origin" else DryRunner([1 - info[q]["readout_fidelity"] for q in qubits])
    for jid in [x for x in a.drop.split(",") if x]:
        if jid in jobs:
            print(f"  dropping {jid} ({len(jobs[jid]['keys'])} circuits): they will be submitted again", flush=True)
            jobs.pop(jid)
    json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
    pending = {k for j in jobs.values() for k in j["keys"]}
    todo = [r for r in recs if r["key"] not in raw and r["key"] not in pending]
    queue = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    while queue:
        part = queue.pop(0)
        try:
            jid = runner.submit(part, a.shots)
        except Exception as e:
            if len(part) <= 10:
                print(f"  submission failed ({e}); stopping. Run the same command later: it resumes."); break
            print(f"  submission of {len(part)} circuits failed ({e}); splitting", flush=True)
            queue[:0] = [part[:len(part) // 2], part[len(part) // 2:]]; continue
        jobs[jid] = dict(keys=[r["key"] for r in part], shots=a.shots, submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(jobs, open(jobs_f, "w"), indent=1); print(f"  submitted {jid}: {len(part)} circuits", flush=True)
    for jid, j in list(jobs.items()):
        if all(k in raw for k in j["keys"]): continue
        if hasattr(runner, "n_expected"): runner.n_expected[jid], runner.shots_of[jid] = len(j["keys"]), j["shots"]
        if a.nowait and hasattr(runner, "status"):
            st = runner.status(jid)
            if st not in ("FINISHED", "FAILED"):
                try:      # the status endpoint can lag behind: accept a complete result
                    r_ = runner.qc.QCloudJob(jid).result(); n_ = len(r_.get_counts_list() or [])
                except Exception:
                    n_ = 0
                if n_ == len(j["keys"]): st = "FINISHED"
            if st not in ("FINISHED", "FAILED"):
                print(f"  {jid}: {st}, not collected yet (--nowait)", flush=True); continue
        try:
            counts, info_ = runner.fetch(jid)
        except JobFailed as e:
            print(f"  {e}; re-submit on the next call"); jobs.pop(jid); continue
        for k, c in zip(j["keys"], counts):
            raw[k] = dict(counts=counts_to_logical(c, len(qubits)), job=jid)
        j.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), info=info_)
        json.dump(raw, open(raw_f, "w")); json.dump(jobs, open(jobs_f, "w"), indent=1, default=str)
        print(f"  collected {jid}", flush=True)
    print(f"done: {len(raw)}/{len(recs)} circuits in {out_dir}")
    if len(raw) == len(recs): analyze(out_dir)


if __name__ == "__main__":
    main()
