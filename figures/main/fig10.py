"""Fig. 2: loss memory on ibm_kingston. a: schematic; b-d: data (numbers/loss.json, written by the analysis of run IBM_ibm_kingston_loss)."""
import json, numpy as np, re, subprocess
src = open("sch.py").read(); exec(src[:src.index("def bell_out")] + src[src.index("def bell_out"):].split("\n\n")[0].split("\n# ")[0])
D = json.load(open("numbers/loss.json")); E = D["E"]; O = D["out"]; J = D["J"]
S = new(38)
# card 1: one use of the memory
crd(S, 3, 1, 50, 36, "One use, half of the memory lost"); lost = [0, 1, 1, 0, 1, 0, 0, 1]
for j, L in enumerate(lost):
    x = 10 + 5.4 * j; S.line(x, 11.5, x, 20.5, c="#bdbdbd" if L else K, w=.3 if L else .55); S.circle(x, 11.5, 1.45, "url(#sB)")
    if L: S.circle(x, 20.5, 1.45, "#ffffff", stroke="#a6a6a6", sw=.25); S.line(x - .8, 19.7, x + .8, 21.3, c="#a6a6a6", w=.3); S.line(x - .8, 21.3, x + .8, 19.7, c="#a6a6a6", w=.3)
    else: S.circle(x, 20.5, 1.45, "url(#sO)")
    T(S, x, 26.4, "1" if L else "0", 2.3, fill="#c0392b" if L else G, weight="bold" if L else "normal")
T(S, 28, 30.2, "record of lost qubits, read with the memory", 2.1, fill=G)
S.circle(12, 34, .9, "url(#sB)"); T(S, 13.8, 34.8, "system", 2.1, anchor="start"); S.circle(29, 34, .9, "url(#sO)"); T(S, 30.8, 34.8, "memory", 2.1, anchor="start")
# card 2: circuit
crd(S, 57, 1, 76, 36, "Circuit at every site"); ys, ym = 14, 24
for y in (ys, ym): ket(S, 66, y, "|0⟩"); wire(S, 67, 120, y)
bell_in(S, 71, ys, ym); block(S, 80, ym - 3, 14, 6, fill=PORNG); T(S, 87, ym + .85, "loss *ε*", 2.4)
T(S, 87, ym + 6.6, "replaced by a random", 2.0, fill=G); T(S, 87, ym + 9.2, "state, recorded", 2.0, fill=G)
for x in (100, 106):
    for y in (ys, ym): gate(S, x, y, "*T*", fill="#7b52ae", tc="#ffffff", stroke="none")
T(S, 103, 8.6, "Pauli frame", 2.0, fill=G)
cnot(S, 112.5, ys, ym); gate(S, 117, ys, "*H*")
for y in (ys, ym): meter(S, 124, y); cwire(S, 126, 129.5, y); wire(S, 118.8 if y == ys else 120, 122, y)
T(S, 118, ym + 6.6, "Bell measurement", 2.0, fill=G)
# card 3: result at 1/2
crd(S, 137, 1, 40, 36, "At a loss of one half")
T(S, 157, 11.2, "store one qubit", 2.3, fill="#26663b", weight="bold"); T(S, 157, 15.0, "impossible with any code", 2.1); T(S, 157, 18.2, "(capacity zero)", 2.1, fill=G)
S.line(143, 20.6, 171, 20.6, c="#dcdfe4", w=.3)
T(S, 157, 25.2, "learn", 2.3, fill="#b85f12", weight="bold"); T(S, 157, 29.0, "advantage grows by", 2.1); T(S, 157, 33.2, "%.2f bits per site" % O["0.5"]["growth"], 2.7, weight="bold")
label(S, .3, 3.6, "a"); S.save("a10")
from st import *
g = np.array([O[str(e)]["growth"] for e in E]); ci = np.array([O[str(e)]["ci"] for e in E]); g0 = g[0]; e = np.linspace(0, .8, 400); pr = g0 + .75 * np.log2(1 - e)
fig = plt.figure(figsize=(W2, 56 * MM)); a = mmax(fig, 11, 6, 46, 40)
a.axvspan(0, .5, color="#e1f0e5", lw=0); a.axvspan(.5, 2 / 3, color="#fcebd9", lw=0); a.axvspan(2 / 3, .8, color="#cddff3", lw=0); a.axhline(0, color=INK, lw=.5)
for v in (.5, 2 / 3): a.plot([v, v], [-.75, 1.02], color=INK, lw=.6, ls=(0, (3, 2)))
a.plot(e, np.maximum(0, 1 - 2 * e), color=GREEN, lw=1.3); a.plot(e, pr, color=INK, lw=.9)
a.errorbar(E, g, yerr=[g - ci[:, 0], ci[:, 1] - g], fmt="o", color=ORNG, ms=4, mec="white", mew=.5, elinewidth=.8, zorder=5, clip_on=False)
a.set_xlim(-.01, .8); a.set_ylim(-.75, 1.22); a.set_xticks([0, .5, 2 / 3]); a.set_xticklabels(["0", "1/2", "2/3"]); a.set_yticks([-.5, 0, .5, 1]); a.set_xlabel(r"loss probability $\varepsilon$"); a.set_ylabel("rate (bits per site)")
a.text(.25, 1.1, "storage possible", ha="center", va="center", fontsize=6, color="#26663b"); a.text(.583, 1.1, "storage\nimpossible", ha="center", va="center", fontsize=5.5, color="#8a4a10", linespacing=1.0)
a.text(.2, .37, "quantum\ncapacity", ha="right", va="center", fontsize=6, color="#26663b"); a.text(.30, .66, "learning\nadvantage", fontsize=6, color="#b85f12", va="center")
b = mmax(fig, 72, 6, 46, 40); cm = CO; b.axhline(0, color=INK, lw=.5); w = np.arange(0, 17)
for i, ee in enumerate(E[1:]):
    c = cm(i / 5.); s = O[str(ee)]["growth"]; b.plot(w, s * w, color=c, lw=.9); d = J[str(ee)]; k = [int(q) for q in d]; b.plot(k, [d[str(q)][0] for q in k], "o", color=c, ms=3.2, mec="white", mew=.4, zorder=4)
    y = s * 16 + {0.3: 0, .45: 0, .5: .15, .55: 0, .6: 0, .7: 0}[ee]; b.text(16.4, y, f"{ee:g}", color=c, fontsize=6, va="center")
b.text(16.4, 9.1, r"$\varepsilon$", fontsize=6.5, va="center"); b.set_xlim(0, 16); b.set_ylim(-7.5, 9); b.set_xticks([0, 4, 8, 12, 16]); b.set_xlabel("number of sites $w$"); b.set_ylabel(r"joint advantage $\log_2A_w$")
c = mmax(fig, 134, 6, 43, 40); M = np.array([O[str(q)]["mu"] for q in E]); c.axhspan(0, .5, color=PK, lw=0); c.axhline(.5, color=INK, lw=.6)
for j in range(16): c.plot(e, M[0, j] * (1 - e) ** .75, color=BLUE, alpha=.3, lw=.6); c.plot(E, M[:, j], "o", color=BLUE, ms=2.2, mec="white", mew=.2, alpha=.8)
c.plot([.5, .5], [0, 1], color=INK, lw=.6, ls=(0, (3, 2))); c.text(.51, .9, "capacity\nzero", fontsize=6, color=INK, va="center"); c.text(.02, .52, "advantage grows", fontsize=6, color=GREY, va="bottom")
c.set_xlim(-.01, .78); c.set_ylim(.2, 1); c.set_xticks([0, .5, 2 / 3]); c.set_xticklabels(["0", "1/2", "2/3"]); c.set_yticks([.2, .4, .6, .8, 1]); c.set_xlabel(r"loss probability $\varepsilon$"); c.set_ylabel(r"per-site factor $\mu_j$")
lab(fig, .3, 4, "b"); lab(fig, 61, 4, "c"); lab(fig, 123, 4, "d"); fig.savefig("p10.pdf")
from compose import compose
def h(p):
    W, H = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", p], capture_output=True, text=True).stdout).groups()); return round(180 * H / W, 2)
compose("F10", [(p, h(p)) for p in ("a10.pdf", "p10.pdf")])
