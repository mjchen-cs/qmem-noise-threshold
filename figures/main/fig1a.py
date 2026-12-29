"""Fig. 1a: illustrated schematic of the learning task with a noisy quantum memory."""
import math
from svgkit import *

S = SVG(180, 72)
S.lin("gProc", "#5b9bd8", "#2c6fbb"); S.lin("gNoise", "#f5b169", "#e07a26"); S.lin("gMeas", "#3a4a72", "#22315a")
S.lin("gDec", "#9673c6", "#6a449f"); S.lin("gCard", "#fafbfc", "#f1f3f6"); S.lin("gBar", "#5b9bd8", "#2c6fbb", 1, 0)
S.lin("gGrey", "#d9d9d9", "#9e9e9e", 1, 0); S.rad("sSys", BLUE); S.rad("sMem", ORNG)
S.raw('<pattern id="noiseDots" width="2.4" height="2.4" patternUnits="userSpaceOnUse">'
      '<circle cx="0.6" cy="0.7" r="0.26" fill="#fff" fill-opacity="0.5"/><circle cx="1.8" cy="1.8" r="0.17" fill="#fff" fill-opacity="0.4"/></pattern>')

S.text(0.3, 4.6, "a", 3.0, anchor="start", weight="bold")
for x, t in ((15, "1  Entangle"), (39, "2  Query and store"), (67, "3  Measure"), (97, "4  Decode")):
    S.text(x, 4.6, t, 2.5, weight="bold", fill=INK)

sys_y = {"1": 11.0, "2": 15.6, "n": 24.0}; mem_y = {"n": 34.5, "2": 42.9, "1": 47.5}
X0, X1 = 11.0, 60.0
for d in (sys_y, mem_y):
    for k, y in d.items(): S.line(X0, y, X1, y, c="#3b4252", w=0.3)
S.text(X0 + 2.6, 20.6, "⋮", 2.8, fill=GREY); S.text(X0 + 2.6, 39.6, "⋮", 2.8, fill=GREY)
S.text(3.6, 17.5, "system qubits", 2.1, fill=GREY, rot=-90); S.text(3.6, 41.0, "memory qubits", 2.1, fill=GREY, rot=-90)
cols = {"1": "#5a5a5a", "2": "#5a5a5a", "n": "#5a5a5a"}
for k in ("1", "2", "n"):
    ys, ym = sys_y[k], mem_y[k]; bulge = {"1": 5.0, "2": 3.8, "n": 2.5}[k]
    pts = []
    for i in range(121):
        t = i / 120; y = ys + (ym - ys) * t
        x = X0 + 1.0 - bulge * math.sin(math.pi * t) + 0.3 * math.sin(2 * math.pi * 7 * t) * math.sin(math.pi * t) ** 0.6
        pts.append(f"{x:.2f},{y:.2f}")
    S.raw(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{cols[k]}" stroke-width="0.42"/>')
    for y, g in ((ys, "sSys"), (ym, "sMem")):
        S.circle(X0 + 2.6, y, 1.45, "url(#" + g + ")", shadow=True)
        S.text(X0 + 2.6, y + 0.8, "*n*" if k == "n" else k, 1.9, fill="#ffffff", weight="bold")

S.rect(27, 7.6, 23, 19.8, "url(#gProc)", rx=2.2, shadow=True)
S.text(38.5, 16.0, "*Λ*_{*P*}", 5.2, fill="#ffffff", weight="bold")
S.text(38.5, 21.0, "unknown Pauli channel", 2.05, fill="#e6fbff")
S.text(38.5, 23.8, "*P* ∈ {*I*, *X*, *Y*, *Z*}^{*n*}", 2.05, fill="#e6fbff")
S.rect(27, 31.6, 23, 19.8, "url(#gNoise)", rx=2.2, shadow=True)
for cx, cy in ((29.4, 34.8), (46.8, 34.6)):
    S.path(f"M{cx},{cy} l1.0,-1.6 l-0.2,1.0 l1.0,-0.2 l-1.2,1.9 l0.25,-1.0 z", c="none", fill="#ffffff")
S.text(38.5, 40.0, "*N*_{*λ*}", 5.2, fill="#ffffff", weight="bold")
S.text(38.5, 45.0, "memory noise", 2.05, fill="#fff3ea")
S.text(38.5, 47.8, "(*λ*_X, *λ*_Y, *λ*_Z) per qubit", 2.05, fill="#fff3ea")

S.rect(60, 7.6, 13, 43.8, "url(#gMeas)", rx=2.2, shadow=True)
for y in (13.0, 29.5, 46.0): S.meter(66.5, y)
S.text(66.5, 21.6, "Bell", 2.2, fill="#dfe8ff", weight="bold"); S.text(66.5, 38.1, "basis", 2.2, fill="#dfe8ff", weight="bold")
S.text(66.5, 54.8, "one per pair", 2.0, fill=GREY)
for y in (13.0, 29.5, 46.0):
    S.path(f"M73.5,{y} C76.6,{y} 76.8,29.5 79.6,29.5", c="#4b5563", w=0.3, dash="0.9,0.5")
for y, b in ((11.2, "01"), (27.6, "11"), (48.4, "10")):
    S.text(75.6, y, b, 1.8, fill=GREY, mono=True)

S.rect(80, 18.6, 21, 22, "url(#gDec)", rx=2.2, shadow=True)
xs = [83.6, 88.0, 92.4, 96.8]; ys_ = [22.6, 25.0, 27.4, 29.8]
for i in range(3):
    for j, y in enumerate(ys_):
        jj = j ^ (1 if i % 2 == 0 else 2)
        S.line(xs[i], y, xs[i + 1], ys_[jj], c="#d9ccff", w=0.2); S.line(xs[i], y, xs[i + 1], y, c="#d9ccff", w=0.2)
for x in xs:
    for y in ys_: S.circle(x, y, 0.42, "#ffffff")
S.text(90.5, 34.4, "Walsh–Hadamard", 1.95, fill="#ffffff")
S.text(90.5, 37.2, "argmax |Σ_{*t*} *χ*_{*P*}(*R*′_{*t*})|", 1.95, fill="#ffffff")
S.line(101.3, 29.5, 104.6, 29.5, c="#4b5563", w=0.35, arrow=True)
tiles = ["X", "I", "Z", "…", "Y"]; tcol = {"X": BLUE, "Y": TEAL, "Z": ORNG, "I": "#a9a9a9"}
for k, t in enumerate(tiles):
    x = 105.6 + k * 2.9
    if t == "…": S.text(x + 1.2, 30.6, "…", 2.2, fill=GREY); continue
    S.rect(x, 27.7, 2.5, 3.6, tcol[t], rx=0.5, shadow=True); S.text(x + 1.25, 30.4, f"*{t}*", 2.0, fill="#ffffff", weight="bold")
S.text(112.3, 25.4, "estimate *P̂*", 2.2, fill=INK, weight="bold")

S.rect(3.5, 58.0, 114.5, 12.8, "#f6f7f9", rx=1.8, stroke="#e1e4e8", sw=0.25)
S.text(6.0, 61.9, "Channel uses needed to identify *P*", 2.15, anchor="start", fill=INK, weight="bold")
S.text(31.0, 65.6, "without memory", 2.1, anchor="end"); S.rect(32.5, 63.8, 82, 2.3, "url(#gGrey)", rx=1.15)
S.text(113.2, 65.55, "Ω(2^{*n*})", 2.05, anchor="end", fill="#ffffff", weight="bold")
S.text(31.0, 69.2, "with memory", 2.1, anchor="end"); S.rect(32.5, 67.4, 20, 2.3, "url(#gBar)", rx=1.15)
S.text(54.0, 69.15, "∝ Π_{*j*} *μ*_{*j*}^{−1};   advantage *A*_{*n*} = Π_{*j*} 2*μ*_{*j*} grows iff *μ* > 1/2", 2.05, anchor="start")

cx0, cy0, cw, ch = 123.0, 1.6, 54.6, 69.6
S.rect(cx0, cy0, cw, ch, "url(#gCard)", rx=2.4, stroke="#dcdfe4", sw=0.3, shadow=True)
S.text(cx0 + 3.0, cy0 + 5.2, "Four letter factors of a site", 2.5, anchor="start", weight="bold", fill=INK)
S.text(cx0 + 3.0, cy0 + 8.6, "*G*_{*ℓ*}: squared visibility of letter *ℓ*;  *G*_{*I*} = 1", 2.0, anchor="start", fill=GREY)
bx0, by0, bh = cx0 + 6.5, cy0 + 50.0, 36.0
vals = [1.0, 0.22, 0.22, 0.90]; names = ["I", "X", "Y", "Z"]; bcol = ["#bdbdbd", BLUE, TEAL, ORNG]
S.line(bx0 - 1, by0, bx0 + 33, by0, c=INK, w=0.3)
for k, (v, nm, c) in enumerate(zip(vals, names, bcol)):
    x = bx0 + 1.0 + k * 8.0
    S.rect(x, by0 - bh * v, 5.6, bh * v, c, rx=0.8, shadow=True)
    S.text(x + 2.8, by0 + 3.0, f"*G*_{{*{nm}*}}", 2.3)
am = sum(vals) / 4; gm = (vals[0] * vals[1] * vals[2] * vals[3]) ** 0.25
S.line(bx0 - 1, by0 - bh * am, bx0 + 33, by0 - bh * am, c=INK, w=0.42, dash="1.2,0.7")
S.line(bx0 - 1, by0 - bh * gm, bx0 + 33, by0 - bh * gm, c=BLUE, w=0.5)
S.line(bx0 - 1, by0 - bh * 0.5, bx0 + 33, by0 - bh * 0.5, c=GREY, w=0.25, dash="0.4,0.5")
S.text(bx0 + 34.2, by0 - bh * am + 0.8, "AM", 2.0, anchor="start")
S.text(bx0 + 34.2, by0 - bh * 0.5 + 0.8, "1/2", 2.0, anchor="start", fill=GREY)
S.text(bx0 + 34.2, by0 - bh * gm + 1.6, "*μ*", 2.2, anchor="start", fill=BLUE, weight="bold")
S.line(cx0 + 3.0, cy0 + 57.6, cx0 + 7.4, cy0 + 57.6, c=INK, w=0.42, dash="1.2,0.7")
S.text(cx0 + 8.6, cy0 + 58.3, "arithmetic mean > 1/2  ⇔  *λ*_X^2 + *λ*_Y^2 + *λ*_Z^2 > 1", 2.0, anchor="start")
S.text(cx0 + 8.6, cy0 + 60.9, "(threshold for every protocol with a Bell input)", 1.9, anchor="start", fill=GREY)
S.line(cx0 + 3.0, cy0 + 64.2, cx0 + 7.4, cy0 + 64.2, c=BLUE, w=0.5)
S.text(cx0 + 8.6, cy0 + 64.9, "geometric mean *μ* > 1/2: the advantage of", 2.0, anchor="start", fill=BLUE)
S.text(cx0 + 8.6, cy0 + 67.3, "Bell sampling grows with system size", 1.9, anchor="start", fill=BLUE)
S.save("fig1a")
print("ok")
