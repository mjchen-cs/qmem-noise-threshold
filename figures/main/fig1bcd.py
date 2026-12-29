"""Fig. 1b-d (vector). b: loss memory, storage against learning (stabilizer codes, one shared excitation per block of k qubits); c: schematic; d: Pauli noise with lambda_X = lambda_Y."""
import json, numpy as np
from st import *
L2 = np.log2
fig = plt.figure(figsize=(W2, 60 * MM)); COL_G = "#fcebd9"; C_EB, C_IN, C_Z, C_ST, C_NC = "#6f98d2", "#cddff3", "#fcebd9", "#e1f0e5", "#ececec"
def D2(a, b): return (np.where(a > 0, a * L2(np.maximum(a, 1e-300) / b), 0)) + (1 - a) * L2((1 - a) / (1 - b))
# growth rates: log2 of the advantage per learned qubit
R = np.linspace(.0005, 1 - 1e-9, 6000)
def code_loss(e): return 1.0 if e < .5 else float(np.max(1 - D2((1 - R) / 2, e) / R))
out = {}
b = mmax(fig, 11, 5, 52, 44); e = np.linspace(0, .995, 400)
b.axvspan(0, .5, color=C_ST, lw=0); b.axvspan(.5, 1, color=COL_G, lw=0); b.axhline(0, color=INK, lw=.5, zorder=1.5)
code = np.array([code_loss(v) for v in e]); k_ = e <= 2 / 3; b.plot(e[k_], code[k_], color=ORNG, lw=1.5, zorder=4); b.plot(2 / 3, 0, "o", color=ORNG, ms=3.6, mec="white", mew=.4, zorder=6)
b.plot(e[e <= .5], 1 - 2 * e[e <= .5], color=GREEN, lw=1.3, zorder=3); b.plot(e[e >= .5], 0 * e[e >= .5], color=GREEN, lw=1.3, zorder=2.5)
ks = (1, 2, 4, 8, 16); cols = [plt.get_cmap("Purples")(v) for v in (.5, .6, .72, .85, .98)]; bl = {}
for kk, col in zip(ks, cols):
    D = 2 ** kk; end = 1 - 1 / (D + 1); xx = np.r_[1 - np.geomspace(1, 1 - end, 300)]; y = L2((1 - xx) * D + xx / D) / kk; bl[kk] = dict(x=list(map(float, xx)), rate=list(map(float, y)))
    b.plot(xx, y, color=col, lw=1.15, zorder=3.5); b.plot(end, 0, "o", color=col, ms=2.6, mec="white", mew=.3, zorder=5, clip_on=False)
for v, y, t, c_ in ((.30, .54, "1", cols[0]), (.565, .53, "2", cols[1]), (.655, .67, "4", cols[2]), (.745, .795, "8", cols[3]), (.86, .925, "$k=16$", cols[4])): b.text(v, y, t, fontsize=6, color=c_, ha="center", va="center", fontweight="bold")
b.plot([.5, .5], [-.12, 1.12], color=INK, lw=.6, ls=(0, (3, 2)), zorder=2)
b.set_xlim(0, 1); b.set_ylim(-.12, 1.32); b.set_yticks([0, .5, 1]); b.set_xticks([0, .5, 2 / 3, 1]); b.set_xticklabels(["0", "1/2", "2/3", "1"]); b.set_ylabel("rate (bits per qubit)"); b.set_xlabel("loss probability of each memory qubit")
b.text(.25, 1.2, "stores and learns", ha="center", va="center", fontsize=6, color="#26663b"); b.text(.75, 1.2, "learns only", ha="center", va="center", fontsize=6, color="#8a4a10", fontweight="bold")
b.text(.15, .33, "quantum\ncapacity", ha="center", va="center", fontsize=6, color="#26663b"); b.text(.03, 1.05, "stabilizer codes", fontsize=6, color="#b85f12")
out["loss"] = dict(x=list(map(float, e)), code=list(map(float, code))); out["blocks"] = {str(a): v for a, v in bl.items()}
c = mmax(fig, 70, 3, 55, 50); c.axis("off"); c.set_xlim(0, 55); c.set_ylim(50, 0)
from matplotlib.patches import FancyBboxPatch, Circle
RED, GRN, BLU = "#c9413a", "#3a9a5b", "#2c6fbb"
def box(x, y, w, h, col): c.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=col, ec="none", alpha=.14))
def dot(x, y, col, r=1.2, fc=None): c.add_patch(Circle((x, y), r, fc=fc or col, ec=col, lw=.5, zorder=4))
c.text(0, 4.2, "one qubit per pair: three risks", fontsize=6.6, fontweight="bold", color="#b85f12")
box(1, 6.3, 53, 11.6, ORNG)
for i in range(3):
    y0 = 8.6 + 3.5 * i; dot(8, y0, BLU); dot(26, y0, ORNG); t = np.linspace(9.2, 24.8, 80); c.plot(t, y0 + .45 * np.sin((t - 9.2) * 2.4), color=GREY, lw=.6)
c.text(8, 21.0, "system", fontsize=6, ha="center", color=BLU); c.text(26, 21.0, "memory", fontsize=6, ha="center", color="#b85f12")
c.text(42, 12.4, "all survive:\n$(1-\\varepsilon)^3$", fontsize=6.4, ha="center", va="center", color=INK, linespacing=1.35)
c.text(0, 26.6, "one shared excitation: one risk", fontsize=6.6, fontweight="bold", color="#5b3a8a")
box(1, 28.7, 53, 17.4, VIOL)
for i in range(3): dot(8, 33.4 + 3.9 * i, BLU)
c.plot([9.6, 10.6, 10.6, 9.6], [31.8, 31.8, 42.8, 42.8], color=GREY, lw=.6); c.plot([10.6, 13.2], [37.3, 37.3], color=GREY, lw=.6)
for g in range(8):
    for a in range(5):
        x0, y0 = 15.2 + 2.95 * a, 30.6 + 1.95 * g; on = g == 4; dot(x0, y0, VIOL, r=.72, fc=VIOL if on else "white")
c.text(29.4, 30.9, "000", fontsize=5, color=GREY, va="center"); c.text(29.4, 38.4, "$i=100$", fontsize=5.4, color="#5b3a8a", va="center"); c.text(29.4, 44.25, "111", fontsize=5, color=GREY, va="center")
c.text(44.8, 37.4, "survives:\n$1-\\varepsilon$", fontsize=6.4, ha="center", va="center", color=INK, linespacing=1.35)
c.text(27.5, 49.2, "position of the excitation $=$ state of the system qubits", fontsize=5.7, ha="center", color=INK)
d = mmax(fig, 137, 5, 41, 44); l = np.linspace(0, 1, 900); X, Z = np.meshgrid(l, l)
P = np.stack([1 + 2 * X + Z, 1 - Z, 1 - Z, 1 - 2 * X + Z]) / 4; no = P[3] < 0; S = (P ** 2).sum(0)
anti = S <= .5 + 4 * np.sqrt(np.maximum(P.prod(0), 0)); rgb = lambda h: tuple(int(h[1 + i:3 + i], 16) / 255 for i in (0, 2, 4))
img = np.ones(X.shape + (3,)); img[:] = rgb("#fdf1e3"); img[2 * X ** 2 + Z ** 2 <= 1] = rgb(C_IN); img[2 * X + Z <= 1] = rgb(C_EB); img[no] = rgb(C_NC)
d.imshow(img, origin="lower", extent=[0, 1, 0, 1], aspect="auto", interpolation="bilinear")
th = np.linspace(0, np.pi / 2, 400); xx, zz = np.sin(th) / 2 ** .5, np.cos(th); k = xx <= (1 + zz) / 2; d.plot(xx[k], zz[k], color=NAVY, lw=1.1)
xs = np.linspace(.5, 1, 300); zs = 1 / (4 * xs ** 2); k = (zs <= 1) & (xs <= (1 + zs) / 2); d.plot(xs[k], zs[k], color=BLUE, lw=.8, ls=(0, (3, 1.6)))
d.plot([0, 1], [0, 1], ":", color=GREY, lw=.5)
for v in (3 ** -.5,): d.plot(v, v, "o", color=INK, ms=2.4, mec="white", mew=.3)
d.text(.035, .1, "entangle-\nment\nbreaking", fontsize=6, color="white", fontweight="bold"); d.text(.30, .62, r"$\sum\lambda^2\leq1$", fontsize=6, ha="center", color=NAVY, fontweight="bold")
d.text(.86, .16, "not a\nchannel", fontsize=6, color=GREY, ha="center"); d.text(.80, .86, "Bell sampling,\nfixed frame", fontsize=6, color="#1d4f8a", ha="center", va="center")
d.set_xlabel(r"$\lambda_X=\lambda_Y$"); d.set_ylabel(r"$\lambda_Z$"); d.set_xlim(0, 1); d.set_ylim(0, 1); d.set_xticks([0, .5, 1]); d.set_yticks([0, .5, 1])
for sp in ("top", "right"): d.spines[sp].set_visible(True)
lab(fig, .3, 3, "b"); lab(fig, 66.5, 3, "c"); lab(fig, 128, 3, "d")
json.dump(out, open("numbers/fig1_rates.json", "w")); fig.savefig("fig1bcd.pdf")
print("ok")
