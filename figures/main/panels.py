import sys; from st import *
J = lambda f: json.load(open(f)); FD = "numbers/"; V = "numbers/"
which = sys.argv[1:] or list("23456789")
L3 = [12, 73.5, 135]; W3 = 42.5
# ------------------------------------------------------------------------------------------------ Fig 2
def f2():
    d = J(FD + "newton_hierarchy.json"); ns = np.array(d["ns"]); Km = np.array(d["Km"]); K, Kc = d["K"], d["Kc1"]; n = J(V + "newton_fine.json"); nr = J(FD + "newton_r.json")
    fig = plt.figure(figsize=(W2, 55 * MM)); a, b, c = [mmax(fig, x, 7.5, W3, 37.5) for x in L3]
    for x, s in zip((0.3, 62.5, 124.5), "bcd"): lab(fig, x, 4.2, s)
    a.axhspan(0.965, 1, color=PK, lw=0); a.axhline(1, color=INK, lw=0.6)
    a.plot(ns, np.full(len(ns), K), color=GREEN); a.plot(ns, Km ** (1 / ns), color=ORNG); a.plot(ns, np.full(len(ns), Kc), color=BLUE)
    a.set_xscale("log"); a.set_xlim(1, 4000); a.set_ylim(0.968, 1.0045); a.set_yticks([0.97, 0.98, 0.99, 1.0])
    a.text(1.4, 1.0021, r"Petz $K$", color=GREEN); a.text(1.4, 0.9855, r"measured $K_{\rm m}(n)^{1/n}$", color="#b85f12"); a.text(1.4, 0.9729, r"common $K_{\rm c}(n)^{1/n}$", color=BLUE)
    a.set_xlabel("number of sites $n$"); a.set_ylabel("value per memory")
    x = np.r_[0, ns]; b.axhspan(-4, 0, color=PK, lw=0); b.axhline(0, color=INK, lw=0.6)
    b.plot(x, x * np.log2(K), color=GREEN); b.plot(x, np.r_[0, np.log2(Km)], color=ORNG); b.plot(x, x * np.log2(Kc), color=BLUE)
    b.plot([1129], [0], "o", color=ORNG, ms=4, mec="white", mew=0.5, zorder=5); b.annotate(r"$n_{\rm crit}=1{,}129$", (1129, 0), (1330, -1.75), color="#b85f12", arrowprops=dict(arrowstyle="-", color="#b85f12", lw=0.5, shrinkB=2))
    b.text(2150, 5.7, "Petz", color=GREEN, ha="right"); b.text(3050, 2.7, "measured", color="#b85f12", ha="left"); b.text(170, -3.5, r"common: $-0.041$ bits per site", color=BLUE)
    b.set_xlim(0, 4000); b.set_ylim(-4, 7); b.set_xticks([0, 1000, 2000, 3000, 4000]); b.set_xticklabels(["0", "1,000", "2,000", "3,000", "4,000"]); b.set_xlabel("number of sites $n$"); b.set_ylabel(r"$\log_2$ of the quantity")
    rs = np.array(n["rs"]); c.axhspan(0.9, 1, color=PK, lw=0); c.axhline(1, color=INK, lw=0.6); r0 = 63 / 65
    c.plot(rs, n["K"], color=GREEN); q = np.array(nr["rs"]) >= 0.8; c.plot(np.array(nr["rs"])[q], np.array(nr["Km"])[q], color=ORNG); mn = np.minimum(n["U"], n["K"]); c.plot(rs, mn, color=BLUE)
    c.axvline(r0, color=GREY, lw=0.6, ls=(0, (2, 1.5)))
    for y, col in ((K, GREEN), (d["Km1"], ORNG), (Kc, BLUE)): c.plot([r0], [y], "o", ms=3.6, color=col, mec="white", mew=0.4, zorder=5)
    c.text(0.966, 0.9425, "$r=63/65$", ha="right", color=GREY); c.text(0.806, 0.9935, "Petz", color=GREEN); c.text(0.862, 0.9755, "measured", color="#b85f12", ha="right"); c.text(0.862, 0.9465, r"bound on $K_{\rm c}$", color=BLUE, ha="center")
    c.set_xlim(0.8, 1); c.set_ylim(0.94, 1.0065); c.set_yticks([0.94, 0.96, 0.98, 1.0]); c.set_xlabel("GHZ coherence $r$"); c.set_ylabel("value of one memory"); save(fig, "p2")
# ------------------------------------------------------------------------------------------------ Fig 3
def f3():
    r = J(FD + "relay.json"); rs = np.array(r["rs"]); A = np.array(r["A"]); U, K = np.array(r["U"]), np.array(r["K"]); s = J("numbers/scan_repcodes_dist.json")
    fig = plt.figure(figsize=(W2, 58 * MM)); a, b, c = mmax(fig, 12, 8, W3, 39), mmax(fig, 74, 8, W3, 39), mmax(fig, 141, 8, 38.5, 39)
    for x, l in zip((0.3, 62.5, 129.5), "abc"): lab(fig, x, 4.4, l)
    a.axvspan(0, 0.8, color=PG, lw=0); a.axvspan(0.8, 1, color=PV, lw=0)
    a.plot(rs, np.array(r["maxU"]) - 1, color=VIOL); a.plot(rs, np.array(r["maxK"]) - 1, color=GREEN); a.plot(rs, np.array(r["maxB"]) - 1, color=INK, lw=1.8)
    a.set_yscale("symlog", linthresh=1e-3, linscale=0.6); a.set_ylim(-3e-4, 1.4); a.set_yticks([0, 1e-3, 1e-2, 1e-1, 1]); a.set_xlim(0, 1)
    a.text(0.30, 0.13, r"certificate $U$", color=VIOL, ha="center"); a.text(0.90, 2.6e-3, "Petz $K$", color=GREEN, ha="center"); a.text(0.05, 1.8e-4, r"$\min(U,K)$", color=INK)
    a.text(0.4, 1.7, "proof uses $K$", color=GREEN, ha="center", fontsize=6.2); a.text(0.9, 1.7, "uses $U$", color=VIOL, ha="center", fontsize=6.2)
    a.set_xlabel("probe parameter $r$"); a.set_ylabel(r"maximum over channels $-\,1$")
    Z = np.minimum(U, K); m = b.contourf(rs, A, Z, levels=np.linspace(0.45, 1.0, 45), cmap=SEQ, extend="min")
    for k in m.collections if hasattr(m, "collections") else []: k.set_edgecolor("face")
    m.set_rasterized(True) if hasattr(m, "set_rasterized") else None
    b.contour(rs, A, U, levels=[1 + 1e-9], colors=[VIOL], linewidths=1.2); b.contour(rs, A, K, levels=[1 + 1e-9], colors=[GREEN], linewidths=1.2)
    b.axvline(0.8, color=INK, lw=0.7, ls=(0, (3, 2))); b.text(0.27, 0.44, "$U>1$,\n$K$ certifies", color=INK, ha="center", va="center"); b.text(0.69, 0.13, "both\n$\\leq1$", color=INK, ha="center", va="center")
    b.set_xlabel("probe parameter $r$"); b.set_ylabel(r"$\lambda_X=\lambda_Y$ on the sphere"); b.set_xlim(0, 1); b.set_ylim(0, 2 / 3)
    b.annotate("Newton's channel\n($K>1$, $U$ certifies)", (0.965, 0.6655), (0.60, 0.70), fontsize=6, ha="center", va="bottom", color=GREEN, arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.5), annotation_clip=False)
    cax = mmax(fig, 118.7, 8, 1.8, 39); cb = fig.colorbar(m, cax=cax, ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); cb.outline.set_linewidth(0.5); cax.tick_params(length=1.8, pad=1.5, labelsize=6); cax.set_title(r"$\min(U,K)$", fontsize=6, pad=3)
    for q, col, y in zip("3579", (BLUE, ORNG, GREEN, VIOL), (0.10, 0.22, 0.34, 0.46)):
        g = np.sort(np.maximum(np.array(s[q]["g"]), 0)); c.plot(np.r_[0, g], np.r_[0, np.arange(1, len(g) + 1) / len(g)], color=col, lw=1.6 if q == "3" else 1.1, label=f"$m={q}$" + (" (theorem)" if q == "3" else ""))
    c.axvline(0, color=INK, lw=0.6); c.axvspan(-0.03, 0, color="#f6dcd6", lw=0); c.text(-0.015, 0.5, "violation", rotation=90, ha="center", va="center", fontsize=6, color="#a33a22")
    c.set_xlim(-0.03, 0.25); c.set_ylim(0, 1.02); c.set_xticks([0, 0.1, 0.2]); c.set_xlabel("normalized margin of the bound"); c.set_ylabel("cumulative fraction of cases"); c.legend(loc="lower right"); save(fig, "p3")
# ------------------------------------------------------------------------------------------------ Fig 4
def f4():
    g = J(FD + "gain.json"); q = g["lam"][0] ** 2 + g["lam"][1] ** 2; N = 900
    fig = plt.figure(figsize=(W2, 54 * MM)); a = mmax(fig, 12, 7, 66, 37.5); b = mmax(fig, 102, 7, 76, 37.5); lab(fig, 0.3, 4.2, "b"); lab(fig, 89, 4.2, "c")
    R, L = np.meshgrid(np.linspace(0, 0.9995, N), np.linspace(0, np.sqrt(1 - q), N)); t0 = (R + L) / (1 + R * L); t1 = (L - R) / (1 - R * L); D = 1 - R * R * L * L; cp2 = (1 - R * R) * q / D
    Cm = np.sqrt((1 + t0 ** 2) * (1 + t1 ** 2)) - (abs(1 + t0 * t1) + 2 * cp2); Cd = ((t0 - t1) / 2) ** 2 - cp2
    M = np.where(Cm >= 0, 0, np.where(Cd >= 0, 1, 2)); im = np.array([[223, 234, 246], [246, 196, 150], [252, 235, 217]], np.uint8)[M]
    a.imshow(im, origin="lower", extent=[0, 1, 0, np.sqrt(1 - q)], aspect="auto", interpolation="nearest")
    a.contour(R, L, Cm, levels=[0], colors=[BLUE], linewidths=1.1); a.contour(R, L, Cd, levels=[0], colors=["#cf6a1a"], linewidths=1.1)
    a.text(0.80, 0.2, "condition (C) holds:\n$K_{\\rm c}$ multiplicative,\neigenbasis optimal", ha="center", va="center", color=BLUE); a.text(0.25, 0.62, r"$\sigma_x$ basis optimal:" + "\ncollective gain possible", ha="center", va="center", color="#9a4b0e")
    a.plot([g["r"]], [g["lam"][2]], "*", color=INK, ms=8, mec="white", mew=0.5); a.annotate("certified block", (g["r"], g["lam"][2]), (0.25, 0.33), ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkB=4))
    i = np.argmin(abs(L[:, 0] - 0.55)); xb = R[0][M[i] == 1].mean(); a.annotate("narrow band:\neigenbasis,\n(C) fails", (xb, 0.55), (0.88, 0.64), ha="center", va="center", fontsize=6, color="#9a4b0e", arrowprops=dict(arrowstyle="-", lw=0.5, color="#9a4b0e"))
    a.set_xlabel("probe parameter $r$"); a.set_ylabel(r"$\lambda_\parallel$ (along the Schmidt axis)"); a.set_yticks([0, 0.2, 0.4, 0.6])
    n = np.arange(1, 5); env = (g["u"] / (g["V1"] / g["tw"])) ** n - 1; lo = 3e-7
    b.fill_between(n, env, 1, color=PV, lw=0); b.plot(n, env, "-", color=VIOL); b.plot(n, env, "o", color=VIOL, ms=3.4, mec="white", mew=0.4)
    b.text(2.5, 0.23, "excluded by the certificate", ha="center", color=VIOL); b.set_yscale("symlog", linthresh=1e-6, linscale=0.7); b.set_ylim(-3e-7, 1); b.set_xlim(0.8, 4.2); b.set_xticks(n)
    b.axhline(0, color=INK, lw=0.6); b.plot(n[:3], [0] * 3, "o", mfc="white", mec=BLUE, mew=1, ms=4.6, clip_on=False, zorder=5); v = g["ratio4_cert"] - 1; b.plot([4], [v], "o", color=BLUE, ms=5.4, mec="white", mew=0.4)
    b.annotate("", (4, env[3] * 0.72), (4, v * 1.6), arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.6)); b.text(3.93, 1.6e-3, "gain at least $2.4\\times10^{-5}$,\n5,000 times below\nthe certificate" if 0 else "true optimum\nlies in between", ha="right", va="center", color=GREY)
    b.annotate(r"certified gain $2.4\times10^{-5}$", (4, v), (3.82, 6e-6), ha="right", va="center", color=BLUE, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.5, shrinkB=3)); b.text(2, 6e-7, "numerical optimum: no gain", ha="center", color=BLUE)
    b.set_yticks([0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); b.set_xlabel("number of blocks measured together, $n$"); b.set_ylabel(r"collective gain $K_{\rm c}(n)/K_{\rm c}(1)^n-1$"); save(fig, "p4"); print("certificate/gain", env[3] / v)
# ------------------------------------------------------------------------------------------------ Fig 5
def f5():
    S = J(V + "MS_summaryU_origin_pairs_raw.json"); A = [0.40, 0.56, 0.64, 0.72, 0.80, 0.88]; cols = [CO(0.75), CO(0.35), "#8a8f98", CB(0.12), CB(0.5), CB(1.0)]; key = lambda a: f"bare_dz{int(round(100 * a)):02d}"
    fig = plt.figure(figsize=(W2, 101 * MM)); a, b, c = [mmax(fig, x, 7.5, W3, 38) for x in L3]; d = mmax(fig, 12, 63, 105.5, 27.5); e = mmax(fig, 136, 63, W3, 27.5)
    for x, y, s in ((0.3, 4.2, "b"), (62.5, 4.2, "c"), (124.5, 4.2, "d"), (0.3, 59.5, "e"), (124.5, 59.5, "f")): lab(fig, x, y, s)
    mu1 = np.array([S["bare_dz100"]["mu_sites"][str(j)] for j in range(9)]); g1 = np.exp(np.mean(np.log(mu1))); ast = 0.5 / g1
    a.axhspan(-6, 0, color=PK, lw=0); a.axhline(0, color=INK, lw=0.6); c.axhline(1, color=INK, lw=0.6)
    for i, x in enumerate(A):
        D = S[key(x)]["by_weight"]; w = np.array(sorted(map(int, D))); G = lambda f: np.array([D[str(k)][f] for k in w]); y, ci, R, Rc = G("log2A"), G("log2A_ci"), G("R"), G("R_ci")
        a.plot(w, G("log2A_marg"), "-", color=cols[i], lw=0.9); eb(a, w, y, ci[:, 0], ci[:, 1], cols[i], ms=3.1); a.text(9.45, G("log2A_marg")[-1], f"{x:.2f}", color=cols[i], va="center", fontsize=6.2)
        c.errorbar(w + (i - 2.5) * 0.11, R, yerr=[np.maximum(R - Rc[:, 0], 0), np.maximum(Rc[:, 1] - R, 0)], fmt="o", ms=2.3, color=cols[i], elinewidth=0.6, mec="none")
        m = np.array([S[key(x)]["mu_sites"][str(j)] for j in range(9)]); b.plot(x + np.linspace(-0.014, 0.014, 9), m, "o", ms=2.9, color=cols[i], mec="white", mew=0.3, zorder=4)
    a.text(9.45, 5.2, "$a$", fontsize=6.4); a.set_ylim(-6, 5); a.set_xlim(0.6, 9.3); a.set_xticks(range(1, 10)); a.set_xlabel("number of sites $w$"); a.set_ylabel(r"joint advantage $\log_2A_w$"); a.text(0.8, 4.35, "advantage grows", color=BLUE); a.text(0.8, -5.6, "advantage shrinks", color="#b85f12")
    x = np.linspace(0.36, 1.0, 50); b.axhspan(0.2, 0.5, color=PK, lw=0); b.axhline(0.5, color=INK, lw=0.6); [b.plot(x, m * x, color="#c3c7ce", lw=0.5, zorder=1) for m in mu1]; b.plot(x, g1 * x, color=INK, lw=1.1, zorder=3, label=r"model $\mu_j(1)\,a$"); b.plot(x, x, color=INK, lw=0.8, ls=(0, (3, 2)), label="ideal Bell pair"); b.legend(loc="upper left")
    b.plot([ast], [0.5], "D", ms=4, color="#c0392b", mec="white", mew=0.5, zorder=6); b.annotate(f"predicted reversal\n$a^*={ast:.3f}$", (ast, 0.5), (0.80, 0.33), ha="center", va="center", color="#c0392b", arrowprops=dict(arrowstyle="-", color="#c0392b", lw=0.5, shrinkB=3)); pass
    b.set_xlim(0.36, 1.0); b.set_ylim(0.2, 1.0); b.set_xlabel("dephasing parameter $a$"); b.set_ylabel(r"per-site factor $\mu_j$")
    c.set_ylim(0.4, 2.0); c.set_xlim(0.5, 9.6); c.set_xticks(range(1, 10)); c.set_xlabel("number of sites $w$"); c.set_ylabel(r"factorization ratio $R_w$"); c.text(0.8, 1.82, "independent sites: $R_w=1$", color=INK)
    r = J(V + "rob.json"); gr = [("analysis choices", [r["rob_baseline"], r["rob_noframe"], r["rob_nocrossfit"], r["rob_allsubsets"]]), ("random seeds", list(r["rob_seeds"].values())), ("two halves", list(r["rob_halves"].values())), ("one site left out", [r["rob_loo"][str(k)] for k in range(9)])]
    k = 0; ticks = []
    d.axhline(ast, color="#c0392b", lw=0.7, ls=(0, (3, 2)), zorder=1)
    for i, (nm, ds) in enumerate(gr):
        x0 = k
        for q in ds: d.plot([k, k], [q["astar_model"], q["astar_joint"]], color="#aab0ba", lw=0.7, zorder=2); d.plot(k, q["astar_model"], "_", ms=6.5, mew=1.3, color="#c0392b", zorder=3); d.plot(k, q["astar_joint"], "o", ms=3.7, color=BLUE, mec="white", mew=0.4, zorder=4); k += 1
        if i % 2 == 0: d.axvspan(x0 - 0.75, k - 0.25, color=PK, lw=0, zorder=0)
        ticks.append((x0 + k - 1) / 2); k += 0.5
    d.set_xticks(ticks); d.set_xticklabels([g[0] for g in gr], fontsize=6.6); d.tick_params(axis="x", length=0); d.set_xlim(-0.75, k - 0.75); d.set_ylim(0.614, 0.652); d.set_ylabel(r"reversal point $a^*$")
    d.plot([], [], "o", ms=3.7, color=BLUE, mec="white", label="measured"); d.plot([], [], "_", ms=6.5, mew=1.3, color="#c0392b", label="predicted, no free parameter"); d.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 0.0), columnspacing=1.2)
    s = np.array(J(V + "sim_astar.json")); e.hist(s, bins=np.linspace(0.632, 0.642, 21), color="#c9ced6", edgecolor="white", lw=0.4); e.axvline(r["rob_baseline"]["astar_model"], color="#c0392b", lw=0.9, ls=(0, (3, 2)))
    sd = [r["rob_baseline"]["astar_joint"]] + [q["astar_joint"] for q in r["rob_seeds"].values()]; e.plot(sd, [10.2] * len(sd), "o", ms=3.7, color=BLUE, mec="white", mew=0.4)
    e.text(0.6312, 10.2, "measured", color=BLUE, va="center"); e.text(0.6312, 5.6, "simulated\nscans", color=GREY, va="center"); e.text(r["rob_baseline"]["astar_model"] + 0.0002, 12.2, "model", color="#c0392b", va="center"); e.set_xlim(0.631, 0.6415); e.set_ylim(0, 13); e.set_yticks([0, 4, 8, 12]); e.set_xticks([0.632, 0.636, 0.640]); e.set_xlabel(r"reversal point $a^*$"); e.set_ylabel("number of scans"); print("n seeds", len(sd), len(s)); save(fig, "p5")
# ------------------------------------------------------------------------------------------------ Fig 6
def f6():
    G = J(V + "site_G.json"); rows = J(V + "fig3_numbers.json")["rows"]; S0 = J(V + "MS_summaryU_origin_pairs_raw.json")
    fig = plt.figure(figsize=(W2, 122 * MM))
    for x, y, s in ((0.3, 4.2, "a"), (92, 4.2, "b"), (0.3, 66, "c"), (92, 66, "d")): lab(fig, x, y, s)
    # a: measured (|lambda_X|, |lambda_Y|, |lambda_Z|) of every site against the sphere octant (orthographic projection, painter's order)
    a = mmax(fig, 4, 3, 80, 57); a.axis("off"); a.set_aspect("equal"); el, az = np.radians(24), np.radians(68)
    v = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); r_ = np.array([-np.sin(az), np.cos(az), 0]); u_ = np.cross(v, r_); pr = lambda p: (np.asarray(p) @ r_, np.asarray(p) @ u_)
    ln = lambda p, q, **k: a.plot(*zip(pr(p), pr(q)), **k)
    for p, q in (((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1))): ln(p, q, color="#b5bac3", lw=0.6, zorder=1)
    th = np.linspace(0, np.pi / 2, 60); ph = np.linspace(0, np.pi / 2, 60); from matplotlib.collections import PolyCollection; ps, cs = [], []; Lt = np.array([0.55, 0.15, 0.82]); Lt /= np.linalg.norm(Lt); sp = lambda t, f: np.array([np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)])
    for i in range(59):
        for j in range(59):
            q = [sp(th[i], ph[j]), sp(th[i + 1], ph[j]), sp(th[i + 1], ph[j + 1]), sp(th[i], ph[j + 1])]; n = sp((th[i] + th[i + 1]) / 2, (ph[j] + ph[j + 1]) / 2); k = max(n @ Lt, 0); ps.append(np.column_stack(pr(q))); cs.append(tuple(np.clip(np.array([0.50, 0.68, 0.88]) * (0.62 + 0.45 * k) + 0.10 * k ** 20, 0, 1)))
    pc = PolyCollection(ps, facecolors=cs, edgecolors=cs, linewidths=0.2, zorder=3); pc.set_rasterized(True); a.add_collection(pc)
    for k in np.linspace(0, np.pi / 2, 4):
        for cu in (np.array([sp(t, k) for t in th]), np.array([sp(k, f) for f in ph])): a.plot(*pr(cu), color="white", lw=0.45, alpha=0.8, zorder=4)
    E = [((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)), ((1, 0, 1), (1, 1, 1)), ((1, 1, 1), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]
    for p, q in E: ln(p, q, color="#8d939d", lw=0.55, zorder=5 if (1, 1, 1) in (p, q) or 1 else 2)
    t = np.linspace(0, 1, 40)[:, None]; a.plot(*pr(np.hstack([t, t, t])), color=ORNG, lw=0.9, ls=(0, (3, 2)), zorder=6); a.plot(*pr(np.hstack([t, t, t * 0 + 1])), color=BLUE, lw=0.9, ls=(0, (3, 2)), zorder=6)
    for g in sorted(G, key=lambda g: np.sqrt(np.maximum(g["G"], 0)) @ v):
        l = np.sqrt(np.maximum(g["G"], 0)); f = g["code"]; ins = sum(g["G"]) <= 1; c = GREY if f == "dz100" else ORNG if f[:2] == "dp" else BLUE; m = "D" if f == "dz100" else "s" if f[:2] == "dp" else "o"
        X, Y = pr(l); a.plot(X, Y, m, ms=2.7 if m != "o" else 3.0, color=c, mfc="white" if ins else c, mec=c if ins else "white", mew=0.7 if ins else 0.3, zorder=8)
    for p, s, o in (((1, 0, 0), r"$|\lambda_X|$", (-0.09, -0.05)), ((0, 1, 0), r"$|\lambda_Y|$", (0.09, -0.05)), ((0, 0, 1), r"$|\lambda_Z|$", (-0.02, 0.09))): X, Y = pr(p); a.text(X + o[0], Y + o[1], s, ha="center", va="center", zorder=9)
    X, Y = pr((1, 1, 1)); a.plot(X, Y, "o", ms=3, color=INK, zorder=9); a.annotate("no noise", (X, Y), (X - 0.42, Y + 0.02), ha="right", va="center", color=INK, zorder=9, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkB=2))
    a.set_xlim(-1.25, 1.75); a.set_ylim(-0.72, 1.12)
    hy = 0.92
    for m, c, s, fc in (("D", GREY, "no injected noise", GREY), ("o", BLUE, "dephasing", BLUE), ("s", ORNG, "depolarizing", ORNG), ("o", INK, r"open: inside, $\Sigma_j\leq1$", "white")): a.plot(0.93, hy, m, ms=3.3, color=c, mfc=fc, mec=c, mew=0.7, clip_on=False); a.text(0.99, hy, s, va="center"); hy -= 0.115
    a.text(0.93, 0.36, r"surface: $\Sigma=1$", color="#3c6ea8", va="center"); a.text(0.93, 0.25, "dashed: ideal families", color=GREY, va="center")
    x = np.linspace(0.4, 3, 300); b, c = mmax(fig, 103, 7.5, 74.5, 46), mmax(fig, 12, 69.5, 72, 42)
    for q in (b, c): q.axvspan(0.4, 1, color="#dfeaf6", lw=0); q.axvline(1, color="#2c6fbb", lw=0.8); q.set_xlim(0.5, 2.7); q.set_xticks([0.5, 1, 1.5, 2, 2.5])
    b.axhline(0, color=INK, lw=0.6); c.axhline(0.5, color=INK, lw=0.6)
    b.plot(x, np.log2((1 + x) / 2), color=INK, lw=1, ls=(0, (3, 2))); b.plot(x, np.log2(2 * (x / 3) ** 0.75), color=ORNG, lw=0.9, ls=(0, (1, 1.4))); xd = x[x > 1.001]; b.plot(xd, np.log2(2 * np.sqrt((xd - 1) / 2)), color=BLUE, lw=0.9, ls=(0, (1, 1.4)))
    c.plot(x, (1 + x) / 4, color=INK, lw=1, ls=(0, (3, 2)))
    for w in rows:
        sg = np.array(w["sigma"]); m = sg.mean(); co, mk = {"dz": (BLUE, "o"), "dp": (ORNG, "s"), "ref": (GREY, "D")}[w["fam"]]; b.errorbar(m, w["slope"], xerr=[[m - sg.min()], [sg.max() - m]], fmt=mk, color=co, ms=4.3 if mk == "o" else 3.9, elinewidth=0.5, mec="white", mew=0.4, zorder=4); c.plot(sg, w["mu"], mk, ms=2.9 if mk == "o" else 2.6, color=co, mec="white", mew=0.25, zorder=3)
    b.set_ylim(-1.7, 1.0); b.set_xlabel(r"effective $\bar\Sigma$ (average over sites)"); b.set_ylabel("growth rate (bits per site)"); c.set_ylim(0, 0.95); c.set_xlabel(r"effective $\Sigma_j$ of each site"); c.set_ylabel(r"per-site factor $\mu_j$")
    b.text(1.36, 0.40, "bound for any Bell input", rotation=23, fontsize=6.2, ha="center", va="center") ; b.text(1.24, -1.45, "ideal Bell, dephasing", color=BLUE, ha="left"); b.text(0.53, -1.28, "ideal Bell,\ndepolarizing", color="#b85f12", va="center", fontsize=6); b.text(0.52, 0.86, r"$\bar\Sigma\leq1$", color=BLUE); b.text(2.66, 0.06, "advantage grows", ha="right", color=GREY); b.text(2.66, -0.16, "shrinks", ha="right", color=GREY)
    b.plot([], [], "o", color=BLUE, ms=4.3, mec="white", label="dephasing"); b.plot([], [], "s", color=ORNG, ms=3.9, mec="white", label="depolarizing"); b.plot([], [], "D", color=GREY, ms=3.9, mec="white", label="no injected noise"); b.legend(loc="lower right", bbox_to_anchor=(1, 0.04))
    c.text(1.25, 0.70, r"bound $(1+\Sigma_j)/4$", ha="center", rotation=29, fontsize=6.4)
    d = mmax(fig, 103, 69.5, 68, 42); dp = sorted([w for w in rows if w["fam"] == "dp"], key=lambda w: w["t"]); d.axhspan(-6, 0, color=PK, lw=0); d.axhline(0, color=INK, lw=0.6); BY = J(V + "dp_byw.json"); n = len(dp); up = [w for w in dp if w["slope"] > 0]
    for i, w in enumerate(dp):
        D = BY[f"{w['t']:.2f}"]; k = np.array(sorted(map(int, D))); y = np.array([D[str(q)]["log2A"] for q in k]); ci = np.array([D[str(q)]["log2A_ci"] for q in k]); ok = (ci[:, 1] - ci[:, 0]) < 6; co = CB((i - (n - len(up))) / (len(up) - 1)) if w in up else CO(0.9 - 0.3 * i)
        d.plot(k, k * w["slope_marg"], "-", color=co, lw=0.9); eb(d, k[ok], y[ok], ci[ok, 0], ci[ok, 1], co, m="s", ms=2.9); d.text(9.35, 9 * w["slope_marg"], f"{w['t']:.2f}", color=co, va="center", fontsize=6.2)
    d.text(9.35, 5.35, r"$\eta$", fontsize=6.6); d.set_xlim(0.6, 9.2); d.set_ylim(-6, 5.2); d.set_xticks(range(1, 10)); d.set_xlabel("number of sites $w$"); d.set_ylabel(r"joint advantage $\log_2A_w$"); d.text(0.8, 4.5, "depolarizing noise, advantage grows", color=BLUE); d.text(0.8, -5.6, "advantage shrinks", color="#b85f12"); save(fig, "p6")
# ------------------------------------------------------------------------------------------------ Fig 7
RUN = [("first day, run 1", "MS_origin_code_raw_mitigate.json", "o", 1), ("first day, run 2", "MS_origin_code_ro_mitigate.json", "s", 1), ("second day", "MS_origin_bias2_mitigate.json", "^", 0), ("third session", "MS_origin_frame_mitigate.json", "D", 0)]
def pts(d, ly, kd):
    o = []
    for k, v in d.items():
        l, q, p = k.split("_", 2)
        if l == ly and q == kd and p.startswith("dz") and p != "dz100": x = v[0]; o.append((int(p[2:]) / 100, x["nu"] ** .75, x["ci"][0] ** .75, x["ci"][1] ** .75))
    return np.array(sorted(o))
def f7():
    N4 = J(V + "fig4_numbers.json"); fig = plt.figure(figsize=(W2, 106 * MM)); a, b, c, d = mmax(fig, 14, 7.5, 70, 37.5), mmax(fig, 105, 7.5, 73, 37.5), mmax(fig, 14, 60, 70, 36.5), mmax(fig, 122, 60, 56, 36.5)
    for x, y, s in ((0.3, 4.2, "b"), (93, 4.2, "c"), (0.3, 56.7, "d"), (93, 56.7, "e")): lab(fig, x, y, s)
    aa = np.linspace(0.45, 0.83, 200); bf = lambda x: ((1 + 2 * np.asarray(x)) / 3) ** 1.5; e2 = N4["end_to_end"]["second day"]
    a.axvspan(e2["rep3"]["astar"], e2["bare"]["astar"], color=PO, lw=0); a.axhline(0.5, color=INK, lw=0.6)
    for i, (nm, f, m, op) in enumerate(RUN[:3]):
        for kd, col in (("bare", BLUE), ("rep3", ORNG)):
            P = pts(J(V + f), "raw", kd); eb(a, P[:, 0] + (i - 1) * .004, P[:, 1], P[:, 2], P[:, 3], col, m, 3.6, op)
            if i == 2: a.plot(aa, 0.5 * (aa / e2[kd]["astar"]) ** e2[kd]["p"], color=col, lw=1)
    a.text(0.62, 0.628, "code grows,\nunencoded\nshrinks", ha="center", va="center", color="#9a4b0e", fontsize=6.2); a.text(0.458, 0.518, "three-qubit code", color="#b85f12"); a.text(0.512, 0.362, "unencoded", color=BLUE)
    a.set_ylim(0.32, 0.66); a.set_ylabel(r"per-site factor $\mu$, end to end"); b.set_ylim(0.285, 0.84); b.set_ylabel(r"per-site factor $\mu$, memory level")
    b.axhspan(0.285, 0.5, color=PK, lw=0); b.axhline(0.5, color=INK, lw=0.6); b.plot(aa, (1 + aa ** 2) / 2, color=INK, lw=0.9, ls=(0, (3, 2))); b.plot(aa, bf(aa), color=GREEN, lw=1.3); b.plot(aa, aa, color=BLUE, lw=0.9, ls=(0, (1, 1.4)))
    P = pts(J(V + RUN[3][1]), "mit", "bareF"); eb(b, P[:, 0] + .008, P[:, 1], P[:, 2], P[:, 3], GREEN, "D", 3.4, True)
    c.axhline(0, color=GREEN, lw=1.3)
    for i, (nm, f, m, op) in enumerate(RUN):
        P = pts(J(V + f), "mit", "rep3"); x = P[:, 0] + (i - 1.5) * .004; D = bf(P[:, 0]); eb(b, x, P[:, 1], P[:, 2], P[:, 3], ORNG, m, 3.5, op); eb(c, x, P[:, 1] - D, P[:, 2] - D, P[:, 3] - D, ORNG, m, 3.5, op, label=nm)
    H = plt.Line2D; b.legend(handles=[H([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label="bound for any Bell input"), H([], [], color=GREEN, lw=1.3, label="ideal Bell sampling, best frame"), H([], [], color=BLUE, lw=0.9, ls=(0, (1, 1.4)), label="ideal Bell sampling, standard frame"),
        H([], [], color=ORNG, marker="D", ls="", ms=3.5, label="three-qubit code, measured"), H([], [], color=GREEN, marker="D", mfc="white", ls="", ms=3.4, label="Bell pair in best frame, measured")], loc="lower right", bbox_to_anchor=(1.0, -0.01), fontsize=5.8)
    c.set_ylim(-0.066, 0.068); c.set_ylabel(r"$\mu_{\rm code}-\mu_{\rm Bell}^{\rm ideal}$"); c.legend(loc="lower left", handlelength=0.8, bbox_to_anchor=(0, -0.01)); c.text(0.826, 0.004, "code better", ha="right", color="#b85f12"); c.text(0.455, -0.0095, "ideal Bell better", color=GREEN)
    for q in (a, b, c): q.set_xlim(0.45, 0.83); q.set_xticks([0.5, 0.6, 0.7, 0.8]); q.set_xlabel("dephasing parameter $a$")
    sel = [p for p in N4["points"] if p["a"] <= 0.645]; mk = {r[0]: (r[2], r[3]) for r in RUN}; po = N4["pooled_a_le_064"]; y = len(sel) + 1.2; T_ = []; d.axvline(0, color=GREEN, lw=1.3); d.axvspan(*po["ci"], color=PO, lw=0)
    for p in sel: m, op = mk[p["session"]]; d.errorbar(p["diff"], y, xerr=[[p["diff"] - p["ci"][0] + p["bf"]], [p["ci"][1] - p["bf"] - p["diff"]]], fmt=m, ms=3.4, color=ORNG, mfc="white" if op else ORNG, mec=ORNG if op else "white", mew=0.8 if op else 0.35, elinewidth=0.75); T_.append((y, f"{p['session']}, $a$ = {p['a']:.2f}")); y -= 1
    d.errorbar(po["mean"], 0.2, xerr=1.96 * (po["ci"][1] - po["mean"]) / 1.96, fmt="D", ms=5, color=INK, elinewidth=1.1); T_.append((0.2, "weighted mean")); d.set_yticks([t[0] for t in T_]); d.set_yticklabels([t[1] for t in T_], fontsize=6); d.tick_params(axis="y", length=0, pad=2); d.spines["left"].set_visible(False)
    d.set_ylim(-0.7, len(sel) + 1.9); d.set_xlim(-0.022, 0.064); d.set_xticks([-0.02, 0, 0.02, 0.04, 0.06]); d.set_xlabel(r"$\mu_{\rm code}-\mu_{\rm Bell}^{\rm ideal}$ for $a\leq0.64$"); save(fig, "p7")
# ------------------------------------------------------------------------------------------------ Fig 8
def f8():
    D = FD; S = J(D + "IBM_life_summary.json"); t = np.round(np.array([r["t_us"] for r in S]) / 5) * 10.05; mu = np.array([r["nu"] for r in S]) ** .75; sl = np.array([r["sumlam2"] for r in S]); O = J(D + "MS_summary_origin_life.json"); Ns = np.array([0, 32, 64, 96, 128, 192, 256]); mo = np.array([[O[k]["nu_sites"][str(j)] for j in range(9)] for k in ["bare_dz100"] + [f"bare_id{n}" for n in Ns[1:]]]) ** .75
    def cr(x, y, l): i = np.argmax(y < l); f = (np.log(y[i - 1]) - np.log(l)) / (np.log(y[i - 1]) - np.log(y[i])); return x[i - 1] + f * (x[i] - x[i - 1])
    fig = plt.figure(figsize=(W2, 56 * MM)); ax = [mmax(fig, x, 7.5, W3, 38.5) for x in L3]
    for x, s in zip((0.3, 62.5, 124.5), "bcd"): lab(fig, x, 4.2, s)
    for a, x, Y, l, c, yl, top, un, pl, pn in ((ax[0], t, mu, .5, BLUE, r"per-site factor $\mu_j$", 1, "µs", "ibm_kingston", 16), (ax[1], t, sl, 1, BLUE, r"effective $\Sigma_j$", 3, "µs", "ibm_kingston", 16), (ax[2], Ns, mo, .5, ORNG, r"per-site factor $\mu_j$", 1, "echo pairs", "Wukong 180", 9)):
        a.axhspan(0, l, color=PK, lw=0); a.axhline(l, color=INK, lw=0.6)
        for j in range(Y.shape[1]): a.plot(x, Y[:, j], "-", color=c, alpha=.28, lw=.7)
        q1, q3 = np.quantile(Y, [.25, .75], axis=1); a.fill_between(x, q1, q3, color=c, alpha=.16, lw=0); m = np.median(Y, 1); a.plot(x, m, "-o", color=c, ms=4, mec="white", mew=.5, lw=1.5, zorder=4, clip_on=False)
        k = cr(x, m, l); a.plot([k], [l], "D", ms=4.6, color="#c0392b", mec="white", mew=.5, zorder=6); a.annotate(f"{k:.0f} µs" if un == "µs" else f"$N={k:.0f}$", (k, l), (k + x[-1] * .13, l + top * .10), color="#c0392b", va="center", arrowprops=dict(arrowstyle="-", color="#c0392b", lw=.5, shrinkB=3)); print(pl, yl, round(k, 1))
        a.set_ylim(0, top); a.set_xlim(0, x[-1] * 1.03); a.set_ylabel(yl); a.text(.98, .97, f"{pl}\nmedian of {pn} pairs", transform=a.transAxes, ha="right", va="top", color=INK, linespacing=1.35); a.text(.98, l / top + .02, "advantage grows" if l == .5 else r"$\Sigma>1$", transform=a.transAxes, ha="right", va="bottom", color=GREY, fontsize=6)
    for a in ax[:2]: a.set_xlabel("storage time $t$ (µs)"); a.set_xticks([0, 50, 100])
    ax[2].set_xlabel("stored echo pairs $N$"); ax[2].set_xticks([0, 100, 200]); save(fig, "p8")
# ------------------------------------------------------------------------------------------------ Fig 9
def f9():
    from a2_predict import predict; from statsmodels.stats.proportion import proportion_confint as pc
    from fig9_rates import data, NP
    s = J(V + "scores.json"); fig = plt.figure(figsize=(W2, 60 * MM)); a, b, c = mmax(fig, 12, 7.5, 43.5, 42), mmax(fig, 74, 7.5, 43.5, 42), mmax(fig, 134, 7.5, 44.5, 42)
    for x, l in zip((0.3, 62.5, 122.5), "bcd"): lab(fig, x, 4.2, l)
    q = s["128"]; v = np.array(q["v"]) / 128; n = np.array(q["c"]); a.bar(v, n, width=2 / 128 * .9, color="#aeb6c2", lw=0); a.set_yscale("log"); a.set_ylim(.6, 6e7); a.set_xlim(-.02, .78); T = q["true"] / 128; a.plot([T, T], [.6, 1], color=ORNG, lw=2.2, solid_capstyle="butt"); a.plot([T], [1.5], "v", ms=5.5, color=ORNG, mec="white", mew=.4)
    a.text(T, 4, "hidden $P$", ha="center", color="#b85f12"); a.text(.76, 2.2e7, r"$n=12$, $N=128$ uses", ha="right"); a.text(.76, 5e6, r"all $4^{12}\approx1.7\times10^7$ strings", ha="right", color=GREY); a.set_xlabel(r"decoder score $S_Q/N$"); a.set_ylabel("number of Pauli strings"); a.set_yticks([1, 1e2, 1e4, 1e6])
    def dr(ax, key, col, run, m, lb):
        nq, t = key; pool, mb, d = data[key]; Ng = np.unique(2 * np.round(2 ** np.arange(np.log2(2 * nq) - 1, 12.01, .125)).astype(int)); Ng = Ng[Ng >= 2 * nq]; pr, _ = predict(nq, t, list(Ng), run=run); ax.plot(Ng, [pr[N] for N in Ng], color=col, lw=1.2)
        N = np.array(sorted(d)); nb = np.array([NP * min(pool // x, mb) for x in N]); k = np.array([round(d[x] * w) for x, w in zip(N, nb)]); lo, hi = pc(k, nb, .05, "wilson"); eb(ax, N, k / nb, lo, hi, col, m, 4, label=lb, zorder=4)
    dr(b, (12, 0.0), BLUE, "life", "o", "$n=12$"); dr(b, (16, 0.0), VIOL, "life", "s", "$n=16$")
    for nq, col in ((12, BLUE), (16, VIOL)): b.annotate("", (2 ** nq, .02), (2 ** nq, .2), arrowprops=dict(arrowstyle="-|>", color=col, lw=1, mutation_scale=7)); b.text(2 ** nq, .23, f"$2^{{{nq}}}$", color=col, ha="center")
    b.text(2 ** 14, .37, "scale without\nmemory", ha="center", color=GREY); b.set_xlim(20, 2 ** 17.2); b.legend(loc="center right", bbox_to_anchor=(1, .75))
    for i, (t, m) in enumerate(zip((0.0, 4.16, 8.32, 12.48), "os^D")): dr(c, (12, t), CO(.12 + .29 * i), "life4", m, "no storage" if t == 0 else f"{t:.1f} µs")
    c.annotate("", (2 ** 12, .02), (2 ** 12, .16), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1, mutation_scale=7)); c.text(2 ** 12.15, .17, "$2^{12}$", color=GREY, ha="left"); c.set_xlim(20, 2 ** 13.2); c.legend(loc="upper left", bbox_to_anchor=(-.01, 1.0), handletextpad=.2)
    for x, tk in ((b, (6, 8, 10, 12, 14, 16)), (c, (6, 8, 10, 12))): x.set_xscale("log", base=2); x.set_xticks([2 ** k for k in tk]); x.minorticks_off(); x.set_ylim(-.02, 1.04); x.set_xlabel("channel uses $N$")
    b.set_xlim(20, 2 ** 17.2); c.set_xlim(7.5, 2 ** 13.3); b.set_ylabel("probability of identifying $P$"); save(fig, "p9")
for k in which: globals()["f" + k]()
