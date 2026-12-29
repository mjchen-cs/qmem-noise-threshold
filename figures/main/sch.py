"""Schematic panels a of Figs 2, 4, 5, 7, 8, 9 (vector SVG). Circuits follow the executed gate order (hardware/circuits.py, ibm_run.py)."""
from nat import *; import nat, json
B2 = 2.2; S1 = 1.95
def new(h): 
    S = SVG(180, h); setup(S); S.lin("bO", "#f5b169", "#e07a26"); S.lin("bB", "#5b9bd8", "#2c6fbb"); S.lin("bV", "#9673c6", "#6a449f"); S.lin("bN", "#3a4a72", "#22315a")
    label(S, 0.3, 3.6, "a"); return S
def crd(S, x, y, w, h, t): S.rect(x, y, w, h, "url(#gCARD)", rx=1.6, stroke="#dcdfe4", sw=0.25); T(S, x + 2, y + 4.2, t, 2.45, anchor="start", weight="bold")
def key(S, x, y, m="memory"):
    S.circle(x, y, 0.6, "url(#sB)", stroke="#333", sw=0.12); T(S, x + 1.3, y + 0.7, "system", S1, anchor="start")
    S.circle(x + 12, y, 0.6, "url(#sO)", stroke="#333", sw=0.12); T(S, x + 13.3, y + 0.7, m, S1, anchor="start")
def dmeter(S, x, y, ang=0.6, w=4.6, h=3.9):
    S.rect(x - w / 2, y - h / 2, w, h, "url(#bN)", rx=0.7); r = 1.45
    S.path(f"M{x - r:.2f},{y + 0.95:.2f} A{r},{r} 0 0 1 {x + r:.2f},{y + 0.95:.2f}", c="#fff", w=0.28); S.line(x, y + 0.95, x + 1.2 * ang, y - 0.35, c="#ffd166", w=0.34)
def bell_in(S, x, ys, ym): gate(S, x, ys, "*H*"); cnot(S, x + 4.6, ys, ym)
def bell_out(S, x, ys, ym):
    cnot(S, x, ys, ym); gate(S, x + 4.6, ys, "*H*"); meter(S, x + 10.6, ys); meter(S, x + 10.6, ym)
    for y in (ys, ym): cwire(S, x + 12.6, x + 15.6, y)
P9 = [(94, 104), (92, 102), (119, 128), (131, 141), (129, 139), (112, 121), (79, 88), (40, 49), (105, 114)]
PL = [(13, 3), (107, 98), (93, 102), (11, 2), (60, 70), (73, 64), (96, 106), (94, 104), (129, 138)]
P16 = [(148, 149), (88, 89), (118, 109), (68, 67), (123, 122), (49, 50), (151, 152), (44, 45), (20, 21), (93, 79), (154, 155), (30, 29), (105, 117), (9, 10), (141, 140), (64, 65)]

# ---------------------------------------------------------------- Fig. 2
S = new(35)
crd(S, 3.5, 0.6, 68, 33.6, "Newton's memory, on each of *n* sites")
S.circle(12, 18, 2.2, "url(#sB)"); T(S, 12, 24, "system", S1, fill=BLUE)
S.rect(23, 13.2, 21, 9.6, "#fff7ef", rx=4.8, stroke=ORNG, sw=0.3)
for x in (27, 33.5, 40): S.circle(x, 18, 2.2, "url(#sO)")
S.path("M14.2,17.6 C17,15.2 20.4,15.2 23.4,16.6", c="#5a5a5a", w=0.4)
T(S, 33.5, 11.4, "*W*_{*r*},  *r* = 63/65", 2.1, fill="#b85f12"); T(S, 33.5, 27.0, "three-qubit bit-flip code", S1, fill=G)
S.line(44.4, 18, 47.0, 18, c="#4b5563", w=0.35, arrow=True)
S.rect(47.5, 10.8, 21, 14.4, "url(#bO)", rx=1.3)
T(S, 58, 15.2, "*N*_{*λ*}^{⊗3}" if 0 else "*N*_{*λ*} on every qubit", 2.1, fill="#fff"); T(S, 58, 19.4, "*λ* = (2/3, 2/3, 1/3)", S1, fill="#fff"); T(S, 58, 23.0, "Σ*λ*^{2} = 1", S1, fill="#fff")
T(S, 6, 32.2, "coherence *r* between |000⟩ and |111⟩", S1, anchor="start", fill=G)
crd(S, 74, 0.6, 105.5, 33.6, "Three detection quantities")
for i, (sy, nm, d1, c, n) in enumerate((("*K*_{c}", "common", "one measurement for every *P*", BLUE, 1), ("*K*_{m}", "measured", "measurement may depend on *P*", ORNG, 3), ("*K*", "Petz", "upper bound from the state", GREEN, 0))):
    x = 77 + 34.2 * i; S.rect(x, 7.2, 30.8, 18.6, "#fff", rx=1.2, stroke=c, sw=0.35)
    T(S, x + 2.4, 12.2, sy, 3.2, anchor="start", fill=c, weight="bold"); T(S, x + 9.6, 12.0, nm, 2.2, anchor="start", weight="bold")
    for k in range(n): dmeter(S, x + 15.4 + (k - (n - 1) / 2) * 6, 17.2, [0.7, 0.1, -0.7][k] if n > 1 else 0.6)
    if n == 0: T(S, x + 15.4, 18.2, "2^{−*H*(*R*|*A*)}" if 0 else "Rényi-2 conditional entropy", S1, fill=c)
    T(S, x + 15.4, 23.8, d1, S1, fill=G)
    if i < 2: T(S, x + 32.5, 17.6, "≤", 3.2)
T(S, 126.7, 30.8, "*K*_{c} ≤ 1  ⇒  Ω(2^{*n*}) uses, as without memory", 2.3, weight="bold")
S.save("a2")

# ---------------------------------------------------------------- Fig. 4: product versus collective measurement
S = new(31)
for x0, t, sub in ((3.5, "Independent measurements", "*K*_{c}(1)^{*n*}"), (63, "One collective measurement", "*K*_{c}(*n*)")):
    crd(S, x0, 0.6, 57, 29.6, t)
    for k in range(4):
        x = x0 + 9.5 + 12.6 * k; S.rect(x - 4.6, 8.0, 9.2, 5.4, "url(#bO)", rx=1.0); T(S, x, 11.5, "*ω*, *D*_{*P*}", S1, fill="#fff")
        S.line(x, 13.4, x, 17.2, c=K, w=0.25)
        if x0 < 10: dmeter(S, x, 19.4)
    if x0 > 10:
        S.rect(x0 + 5, 17.2, 47, 5.2, "url(#bN)", rx=0.9); r = 1.5; x = x0 + 28.5
        S.path(f"M{x - r},{21.1} A{r},{r} 0 0 1 {x + r},{21.1}", c="#fff", w=0.28); S.line(x, 21.1, x + 0.8, 19.6, c="#ffd166", w=0.34)
    T(S, x0 + 28.5, 27.4, ("optimum  " + sub), 2.2)
T(S, 61.75, 16.6, "", 3)
crd(S, 122.5, 0.6, 57, 29.6, "Bounds for every *n*")
T(S, 125, 11.0, "*K*_{c}(1)^{*n*}  ≤  *K*_{c}(*n*)  ≤  *u*^{*n*}", 2.9, anchor="start")
T(S, 125, 17.0, "left: strict for a certified block at *n* = 4", 2.05, anchor="start", fill=BLUE); T(S, 125, 20.4, "(collective measurements gain)", 2.05, anchor="start", fill=BLUE)
T(S, 125, 25.0, "right: multiplicative certificate", 2.05, anchor="start", fill=PURP)
S.save("a4")

# ---------------------------------------------------------------- Fig. 5
S = new(36)
crd(S, 3.5, 0.6, 53, 34.6, "Wukong 180: nine Bell pairs"); wukong(S, 7, 7.4, 46, 21.5, pairs_col(P9), P9); key(S, 7.5, 32)
crd(S, 59, 0.6, 67, 34.6, "Circuit at every site, nine in parallel")
ys, ym = 13.5, 24.5
for y in (ys, ym): ket(S, 66, y, "|0⟩"); wire(S, 66.4, 113.4, y)
bell_in(S, 70.6, ys, ym)
gate(S, 88, ys, "*R*_{*j*}", w=12, h=4.2, fill="url(#bB)", stroke="none", tc="#fff", size=2.5); gate(S, 88, ym, "*N*_{(*a*,*a*,1)}", w=12, h=4.2, fill="url(#bO)", stroke="none", tc="#fff", size=2.4)
bell_out(S, 101.2, ys, ym); T(S, 119.4, ys + 0.8, "*z*", 2.3, anchor="start"); T(S, 119.4, ym + 0.8, "*x*", 2.3, anchor="start")
T(S, 88, 9.8, "*R*_{*j*} ∈ {*I*, *P*_{*j*}} at random", S1, fill=BLUE); T(S, 88, 29.4, "injected dephasing", S1, fill="#b85f12")
T(S, 72.6, 32.6, "Bell pair", S1, fill=G); T(S, 107, 32.6, "Bell measurement", S1, fill=G)
crd(S, 128.5, 0.6, 51, 34.6, "Measured *μ*_{*j*} at *a* = 0.64")
d = json.load(open("numbers/MS_summaryU_origin_pairs_raw.json")); mu = [d["bare_dz64"]["mu_sites"][str(j)] for j in range(9)]
x1, y0, sc = 138, 18, 78.0
for v, t in ((0.4, "0.4"), (0.5, "0.5"), (0.6, "0.6")):
    Y = y0 - sc * (v - 0.5); S.line(x1, Y, 177, Y, c=K if v == 0.5 else "#d4d7dc", w=0.25 if v == 0.5 else 0.2); T(S, x1 - 1, Y + 0.7, t, S1, anchor="end")
for j, m in enumerate(mu):
    x = x1 + 3.2 + 4.1 * j; Y = y0 - sc * (m - 0.5); c = BLUE if m > 0.5 else ORNG
    S.line(x, y0, x, Y, c=c, w=0.5); S.circle(x, Y, 0.9, c, stroke="#fff", sw=0.2); T(S, x, 29.6, str(j + 1), S1)
T(S, 157.6, 33.0, "site *j*", 2.1)
S.save("a5")

# ---------------------------------------------------------------- Fig. 7
S = new(40)
crd(S, 3.5, 0.6, 42, 38.6, "Wukong 180: one chain"); wukong(S, 6.5, 9.5, 36, 20, {111: BLUE, 120: ORNG, 129: ORNG, 138: ORNG}, [(111, 120), (120, 129), (129, 138)]); key(S, 7.5, 35.4, "code memory")
crd(S, 48, 0.6, 131.5, 38.6, "Three-qubit phase-flip code as the memory of one Bell pair")
Y = [11.5, 18.3, 25.1, 31.9]; x0 = 51
for y, l in zip(Y, ("*s*", "*m*_{1}", "*m*_{2}", "*m*_{3}")): T(S, x0, y + 0.8, l, 2.3, anchor="start"); ket(S, x0 + 8.6, y, "|0⟩"); wire(S, x0 + 9, x0 + 92, y)
gate(S, x0 + 12.4, Y[0], "*H*")
for k in range(3): cnot(S, x0 + 17 + 4.4 * k, Y[k], Y[k + 1])
for y in Y[1:]: gate(S, x0 + 31.4, y, "*H*")
gate(S, x0 + 43.5, Y[0], "*R*", w=11, h=4.2, fill="url(#bB)", stroke="none", tc="#fff", size=2.5)
for y in Y[1:]: gate(S, x0 + 43.5, y, "*N*_{(*a*,*a*,1)}", w=11, h=4.2, fill="url(#bO)", stroke="none", tc="#fff", size=2.3)
for y in Y[1:]: gate(S, x0 + 55.6, y, "*H*")
for k in range(3): cnot(S, x0 + 61.2 + 4.4 * k, Y[2 - k], Y[3 - k])
gate(S, x0 + 75, Y[0], "*H*")
for y in Y: meter(S, x0 + 91, y); cwire(S, x0 + 93, x0 + 100, y)
S.rect(x0 + 100, Y[0] - 2.6, 25.5, Y[3] - Y[0] + 5.2, "url(#bV)", rx=1.3)
T(S, x0 + 112.7, 19.4, "syndrome-aware", 2.2, fill="#fff", weight="bold"); T(S, x0 + 112.7, 22.6, "decoding", 2.2, fill="#fff", weight="bold"); T(S, x0 + 112.7, 27.0, "*μ* of the site", 2.05, fill="#fff")
T(S, x0 + 83, Y[0] - 1.6, "*z*", 2.1, fill=G); T(S, x0 + 83, Y[1] - 1.6, "*x*", 2.1, fill=G); T(S, x0 + 82.2, Y[2] + 4.2, "syndrome", S1, fill=G)
for x, t in ((21.6, "encode"), (43.5, "query / injected noise"), (66, "decode (encoder reversed)")): T(S, x0 + x, 37.4, t, S1, fill=G)
S.save("a7")

# ---------------------------------------------------------------- Fig. 8
S = new(37)
crd(S, 3.5, 0.6, 37, 35.6, "ibm\\_kingston: 16 pairs"); heron(S, 6.5, 7.6, 31, 26, pairs_col(P16), P16)
crd(S, 43, 0.6, 92, 35.6, "Storage under the processor's own noise")
ys, ym = 13.5, 24.5
for y in (ys, ym): ket(S, 49.6, y, "|0⟩"); wire(S, 50, 125, y)
bell_in(S, 53.4, ys, ym)
S.rect(68.6, 8.4, 38.0, 20.6, "url(#gPO)", rx=1.0)
for y in (ys, ym): wire(S, 68.6, 106.6, y); gate(S, 64.6, y, "*T*", fill="url(#bV)", stroke="none", tc="#fff"); gate(S, 110.6, y, "*T*", fill="url(#bV)", stroke="none", tc="#fff")
for b in range(2):
    for dx in (3.6, 10.6):
        for y in (ys, ym): gate(S, 69.6 + 14.2 * b + dx, y, "*X*", w=2.9, h=3.1, size=2.0)
for y in (ys, ym): S.rect(98.6, y - 0.8, 4.6, 1.6, "#fbdfc2", rx=0); T(S, 100.9, y + 0.7, "· · ·", 2.4)
S.path(f"M69.8,{ym + 2.5} q0,0.8 0.8,0.8 L75.9,{ym + 3.3} q0.8,0 0.8,0.8 q0,-0.8 0.8,-0.8 L82.8,{ym + 3.3} q0.8,0 0.8,-0.8", c=G, w=0.2)
T(S, 105.8, 7.5, "storage time *t*", 2.1, fill="#b85f12", anchor="end")
T(S, 69.6, 32.4, "block: *τ*/4, *X*, *τ*/2, *X*, *τ*/4", 2.05, anchor="start")
bell_out(S, 115.6, ys, ym); T(S, 63.0, 32.4, "Pauli frame", S1, fill=G); T(S, 121.6, 32.4, "Bell measurement", S1, fill=G)
crd(S, 137.5, 0.6, 42, 35.6, "Wukong 180: 9 pairs"); wukong(S, 140, 8.5, 37, 20, pairs_col(PL), PL); key(S, 141, 33)
S.save("a8")

# ---------------------------------------------------------------- Fig. 9
S = new(37); sc_ = json.load(open("numbers/scores.json")); PP = sc_["128"]["P"]; uses = sc_["uses"]
crd(S, 3.5, 0.6, 58, 35.6, "One use of the hidden channel")
ys, ym = 14.5, 25.5
for y, n_ in ((ys, "system"), (ym, "memory")): wire(S, 13, 47, y); S.line(14.2, y + 1.0, 15.6, y - 1.0, c=K, w=0.22); T(S, 14.9, y - 1.7, "*n*", S1)
S.path(f"M13,{ys} C8.6,{ys + 2} 8.6,{ym - 2} 13,{ym}", c="#5a5a5a", w=0.35); T(S, 7.4, 20.7, "Bell pairs", S1, rot=-90, fill=G)
gate(S, 23.5, ys, "*R*", w=8, h=4.4, fill="url(#bB)", stroke="none", tc="#fff", size=2.5)
S.rect(30, ys - 3.2, 10.6, ym - ys + 6.4, "url(#gPO)", rx=1); T(S, 35.3, 19.4, "store", 2.1); T(S, 35.3, 22.4, "for *t*", 2.1)
S.rect(44, ys - 3.2, 7.4, ym - ys + 6.4, "url(#bN)", rx=1); r = 1.7; S.path(f"M{47.7 - r},{20.9} A{r},{r} 0 0 1 {47.7 + r},{20.9}", c="#fff", w=0.3); S.line(47.7, 20.9, 48.7, 19.2, c="#ffd166", w=0.36)
arrow(S, 51.4, 20, 55.2, 20); T(S, 58.2, 19.6, "2*n*", 2.1); T(S, 58.2, 22.4, "bits", 2.1)
T(S, 32.5, 32.4, "*R*: fresh random Pauli from the (anti)commutant of *P*", S1, fill=G)
crd(S, 64, 0.6, 67.5, 35.6, "Recorded outcomes, *n* = 12")
LET = "IXYZ"; col = {0: "#b9bcc2", 1: "#2c6fbb", 2: "#3a9a5b", 3: "#e07f26"}
T(S, 66.5, 11.6, "hidden *P*", 2.05, anchor="start")
for i, p in enumerate(PP): x = 80 + 4.0 * i; S.rect(x, 8.6, 3.6, 4.0, col[p], rx=0.5); T(S, x + 1.8, 11.4, LET[p], 2.2, fill="#fff", weight="bold")
for r_, (y, t) in enumerate(((16.2, "use 1"), (19.6, "use 2"), (23.0, "use 3"), (26.4, "use 4"))):
    T(S, 66.5, y + 2.0, t, 2.05, anchor="start")
    for i in range(12):
        for k in range(2): S.rect(80 + 4.0 * i + 1.85 * k, y, 1.7, 2.4, "#22315a" if uses[r_][2 * i + k] else "#e3e7ee", rx=0.25)
T(S, 68.6, 31.6, "⋮", 2.0); T(S, 103.8, 34.0, "two bits (*z*, *x*) per pair and use", S1, fill=G)
crd(S, 134, 0.6, 45.5, 35.6, "Exact decoder")
S.rect(138, 8.2, 37.5, 11.2, "url(#bV)", rx=1.2); T(S, 156.7, 12.8, "score of every string *Q*", 2.1, fill="#fff"); T(S, 156.7, 16.8, "*S*_{*Q*} = |Σ_{*t*} *χ*_{*Q*}(*R*′_{*t*})|", 2.2, fill="#fff")
arrow(S, 156.7, 19.8, 156.7, 23.4); T(S, 156.7, 26.6, "*P̂* = string of largest score", 2.2); T(S, 156.7, 31.0, "success if *P̂* = *P*", 2.3, weight="bold")
S.save("a9")
