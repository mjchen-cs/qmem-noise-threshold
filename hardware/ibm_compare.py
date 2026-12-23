"""Compare IBM backends for the cross-platform runs (read-only: uses NO machine time).

For each backend: medians of T1, T2, CZ, single-qubit (sx) and readout errors; queue length; then the best set of
n_pairs Bell pairs (system, memory) chosen greedily by a predicted letter visibility, with no coupler between
qubits of different pairs (induced matching, limits crosstalk). Writes ibm_calib/<backend>_<UTC time>.json.

Credentials are read from the environment only (never pass a token on the command line or in the code):
  QISKIT_IBM_TOKEN     API key
  QISKIT_IBM_INSTANCE  instance CRN or name (optional if the account has one default instance)
  QISKIT_IBM_CHANNEL   default "ibm_quantum_platform"
If QISKIT_IBM_TOKEN is not set, the account saved with QiskitRuntimeService.save_account() is used.

Usage:
  python ibm_compare.py                          # ibm_kingston and ibm_fez, 16 pairs
  python ibm_compare.py --backends ibm_kingston ibm_fez --pairs 20
  python ibm_compare.py --fake                   # offline test with the fake backends shipped with qiskit-ibm-runtime
"""
import os, sys, json, argparse, statistics, datetime

def get_backends(names, fake):
    if fake:
        from qiskit_ibm_runtime import fake_provider as fp
        table = {"ibm_kingston": "FakeKingston", "ibm_fez": "FakeFez", "ibm_marrakesh": "FakeMarrakesh",
                 "ibm_torino": "FakeTorino"}
        return [(n, getattr(fp, table[n])()) for n in names]
    from qiskit_ibm_runtime import QiskitRuntimeService
    tok = os.environ.get("QISKIT_IBM_TOKEN")
    if tok:
        service = QiskitRuntimeService(channel=os.environ.get("QISKIT_IBM_CHANNEL", "ibm_quantum_platform"),
                                       token=tok, instance=os.environ.get("QISKIT_IBM_INSTANCE") or None)
    else:
        service = QiskitRuntimeService()
    return [(n, service.backend(n)) for n in names]

def err(target, op, qargs):
    try:
        p = target[op][qargs]
    except KeyError:
        return None
    if p is None or p.error is None or p.error >= 0.5:
        return None
    return p.error

def analyse(name, backend, n_pairs):
    t = backend.target
    nq = backend.num_qubits
    T1, T2, RO, SX = {}, {}, {}, {}
    for q in range(nq):
        qp = t.qubit_properties[q] if t.qubit_properties else None
        ro, sx = err(t, "measure", (q,)), err(t, "sx", (q,))
        if qp is None or qp.t1 is None or ro is None or sx is None:
            continue
        T1[q], T2[q], RO[q], SX[q] = qp.t1, (qp.t2 or 0.0), ro, sx
    twoq = "cz" if "cz" in t.operation_names else ("ecr" if "ecr" in t.operation_names else None)
    edges = {}
    for qargs in t[twoq]:
        a, b = qargs
        e = err(t, twoq, qargs)
        if e is None or a not in T1 or b not in T1:
            continue
        key = (min(a, b), max(a, b))
        edges[key] = min(e, edges.get(key, 1.0))
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)

    def vis(a, b):
        # letter visibility proxy of the Bell protocol: prepare (H, CNOT) and undo (CNOT, H) = 2 two-qubit gates,
        # about 3 sx per qubit, readout of both qubits
        e2 = edges[(min(a, b), max(a, b))]
        return (1 - 4 / 3 * e2) ** 2 * (1 - 2 * SX[a]) ** 3 * (1 - 2 * SX[b]) ** 3 * (1 - 2 * RO[a]) * (1 - 2 * RO[b])

    cands = sorted(edges, key=lambda e: -vis(*e))
    chosen, used, blocked = [], set(), set()
    for a, b in cands:
        if a in used or b in used or a in blocked or b in blocked:
            continue
        mem, sysq = (a, b) if T1[a] >= T1[b] else (b, a)        # longer T1 stores the memory half
        chosen.append({"system": sysq, "memory": mem, "vis": vis(a, b), "cz_err": edges[(a, b)],
                       "ro_sys": RO[sysq], "ro_mem": RO[mem], "T1_mem_us": T1[mem] * 1e6, "T2_mem_us": T2[mem] * 1e6})
        used |= {a, b}
        blocked |= adj.get(a, set()) | adj.get(b, set())
        if len(chosen) == n_pairs:
            break
    try:
        pending = backend.status().pending_jobs
    except Exception:
        pending = None
    try:
        last = str(backend.properties().last_update_date)
    except Exception:
        last = None
    med = lambda d: statistics.median(d.values()) if d else float("nan")
    vis_list = [c["vis"] for c in chosen]
    prod = 1.0
    for v in vis_list:
        prod *= v
    summary = {"backend": name, "calibration": last, "pending_jobs": pending, "two_qubit_gate": twoq,
               "usable_qubits": len(T1), "usable_edges": len(edges),
               "median_T1_us": med(T1) * 1e6, "median_T2_us": med(T2) * 1e6,
               "median_2q_err": statistics.median(edges.values()), "median_sx_err": med(SX), "median_ro_err": med(RO),
               "pairs_found": len(chosen), "pair_vis_mean": sum(vis_list) / max(1, len(vis_list)),
               "pair_vis_min": min(vis_list) if vis_list else None,
               "pair_vis_geomean": prod ** (1 / max(1, len(vis_list))),
               "pairs_T1_mem_median_us": statistics.median(c["T1_mem_us"] for c in chosen) if chosen else None,
               "pairs": chosen}
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["ibm_kingston", "ibm_fez"])
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--outdir", default="ibm_calib")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%MZ")
    results = []
    for name, be in get_backends(a.backends, a.fake):
        s = analyse(name, be, a.pairs)
        results.append(s)
        with open(os.path.join(a.outdir, f"{name}_{stamp}{'_fake' if a.fake else ''}.json"), "w") as f:
            json.dump(s, f, indent=1)
    rows = [("calibration", "calibration", "{}"), ("pending jobs", "pending_jobs", "{}"),
            ("usable qubits / edges", None, None),
            ("median T1 (us)", "median_T1_us", "{:.0f}"), ("median T2 (us)", "median_T2_us", "{:.0f}"),
            ("median 2q error", "median_2q_err", "{:.2e}"), ("median sx error", "median_sx_err", "{:.2e}"),
            ("median readout error", "median_ro_err", "{:.2e}"),
            (f"pairs found (target {a.pairs})", "pairs_found", "{}"),
            ("pair visibility geomean", "pair_vis_geomean", "{:.4f}"), ("pair visibility min", "pair_vis_min", "{:.4f}"),
            ("memory T1 median (us)", "pairs_T1_mem_median_us", "{:.0f}")]
    w = 26
    print("\n" + "".ljust(w) + "".join(r["backend"].ljust(30) for r in results))
    for label, key, fmt in rows:
        if key is None:
            vals = [f"{r['usable_qubits']} / {r['usable_edges']}" for r in results]
        else:
            vals = [(fmt.format(r[key]) if r[key] is not None else "n/a") for r in results]
        print(label.ljust(w) + "".join(str(v)[:29].ljust(30) for v in vals))
    for r in results:
        print(f"\n{r['backend']} pairs (system-memory, visibility): " +
              ", ".join(f"{c['system']}-{c['memory']}:{c['vis']:.3f}" for c in r["pairs"]))
    if len(results) >= 2:
        best = max(results, key=lambda r: (r["pairs_found"] >= a.pairs, r["pair_vis_geomean"]))
        others = [r for r in results if r is not best]
        gap = best["pair_vis_geomean"] - max(r["pair_vis_geomean"] for r in others)
        print(f"\nHigher pair visibility: {best['backend']} (geomean ahead by {gap:.4f}). "
              "If the gap is below ~0.01, prefer the backend with the shorter queue.")
    print(f"JSON written to {os.path.abspath(a.outdir)}")

if __name__ == "__main__":
    main()
