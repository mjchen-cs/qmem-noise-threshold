"""Flat, journal-style schematic primitives (units mm at print size): thin black lines, white gate boxes,
pale pastel process blocks, no gradients or shadows."""
import json, math
from svgkit import SVG, M
K = "#1a1a1a"; G = "#7f7f7f"; LG = "#bdbdbd"
BLUE, ORNG, GREEN, PURP, RED = "#2c6fbb", "#e5862d", "#3a9a5b", "#7b52ae", "#c9413a"
PBLUE, PORNG, PGREEN, PPURP, PGREY = "url(#gPB)", "url(#gPO)", "url(#gPG)", "url(#gPP)", "url(#gPK)"
def setup(S):
    for gid, a, b in (("gPB", "#e2edf8", "#bcd5ee"), ("gPO", "#fdeedd", "#f7cda0"), ("gPG", "#e4f2e7", "#c3e2ca"),
                      ("gPP", "#efe9f7", "#d4c6ea"), ("gPK", "#f3f3f3", "#e1e1e1"), ("gCARD", "#fafbfc", "#f1f3f6")):
        S.lin(gid, a, b, 0, 1)
    S.rad("sB", BLUE); S.rad("sO", ORNG); S.rad("sBp", "#9fc0e6"); S.rad("sOp", "#f3c293")
def card(S, x, y, w, h, title=None):
    S.rect(x, y, w, h, "url(#gCARD)", rx=1.6, stroke="#dcdfe4", sw=0.25)
    if title: T(S, x + 1.8, y + 3.6, title, 2.3, anchor="start", weight="bold")
FS = 2.3
def T(S, x, y, t, size=FS, anchor="middle", fill=K, weight="normal", rot=None): S.text(x, y, t, size, anchor=anchor, fill=fill, weight=weight, rot=rot)
def wire(S, x1, x2, y, c=K, w=0.25): S.line(x1, y, x2, y, c=c, w=w)
def cwire(S, x1, x2, y, c=K):  # classical double wire
    S.line(x1, y - 0.3, x2, y - 0.3, c=c, w=0.18); S.line(x1, y + 0.3, x2, y + 0.3, c=c, w=0.18)
def gate(S, x, y, t, w=3.6, h=3.4, fill="#ffffff", stroke=K, size=FS, tc=K):
    S.rect(x - w / 2, y - h / 2, w, h, fill, rx=0.35, stroke=stroke, sw=0.25); T(S, x, y + size * 0.36, t, size, fill=tc)
def block(S, x, y, w, h, fill=PBLUE, stroke="none", rx=1.0, t=None, size=2.6):
    S.rect(x, y, w, h, fill, rx=rx, stroke=stroke, sw=0.25)
    if t: T(S, x + w / 2, y + h / 2 + size * 0.36, t, size)
def cnot(S, x, yc, yt, c=K):
    r = 0.85; S.line(x, yc, x, yt + (r if yt > yc else -r), c=c, w=0.25); S.circle(x, yc, 0.5, c)
    S.circle(x, yt, r, "white", stroke=c, sw=0.25); S.line(x - r, yt, x + r, yt, c=c, w=0.25); S.line(x, yt - r, x, yt + r, c=c, w=0.25)
def meter(S, x, y, w=4.0, h=3.4):
    S.rect(x - w / 2, y - h / 2, w, h, "#ffffff", rx=0.35, stroke=K, sw=0.25)
    r = 1.25; S.path(f"M{x - r:.2f},{y + 0.85:.2f} A{r:.2f},{r:.2f} 0 0 1 {x + r:.2f},{y + 0.85:.2f}", c=K, w=0.22)
    S.line(x, y + 0.85, x + 0.95, y - 0.85, c=K, w=0.22, arrow=False)
    S.path(f"M{x + 0.95:.2f},{y - 0.85:.2f} l-0.55,0.12 l0.3,0.38 z", c="none", fill=K)
def ket(S, x, y, t, size=FS): T(S, x, y + size * 0.33, t, size, anchor="end")
def arrow(S, x1, y1, x2, y2, c=K, w=0.25):
    S.line(x1, y1, x2, y2, c=c, w=w); a = math.atan2(y2 - y1, x2 - x1); L, Wd = 1.0, 0.45
    p = [(x2, y2), (x2 - L * math.cos(a) + Wd * math.sin(a), y2 - L * math.sin(a) - Wd * math.cos(a)),
         (x2 - L * math.cos(a) - Wd * math.sin(a), y2 - L * math.sin(a) + Wd * math.cos(a))]
    S.path("M" + " L".join(f"{u:.2f},{v:.2f}" for u, v in p) + " z", c="none", fill=c)
def dashed_box(S, x, y, w, h, c=K): S.rect(x, y, w, h, "none", rx=0, stroke=c, sw=0.22); S.o[-1] = S.o[-1].replace("/>", ' stroke-dasharray="0.9,0.6"/>')
def label(S, x, y, s): T(S, x, y, s, 2.9, anchor="start", weight="bold")
# processor coupling graphs
HE = json.load(open("numbers/heron_edges.json"))
def heron_pos(q):
    k, j = divmod(q, 20)
    if j < 16: return j, 2 * k
    lower = [a for a, b in HE if b == q and a < q] + [b for a, b in HE if a == q and b < q]
    return heron_pos(lower[0])[0], 2 * k + 1
def wukong_pos(q):
    r, c = divmod(q, 9); return c - 0.5 * r, 0.5 * r
def lattice(S, x0, y0, w, h, nodes, edges, pos, nodecol, hot_edges, r=0.36, rh=0.62):
    P = {q: pos(q) for q in nodes}; xs = [p[0] for p in P.values()]; ys = [p[1] for p in P.values()]
    s = min(w / (max(xs) - min(xs)), h / (max(ys) - min(ys)))
    ox = x0 + (w - s * (max(xs) - min(xs))) / 2 - s * min(xs); oy = y0 + (h - s * (max(ys) - min(ys))) / 2 - s * min(ys)
    X = lambda q: (ox + s * P[q][0], oy + s * P[q][1])
    for a, b in edges:
        if a in P and b in P: S.line(*X(a), *X(b), c="#c8c8c8", w=0.2)
    for a, b in hot_edges: S.line(*X(a), *X(b), c=K, w=0.6)
    for q in nodes:
        if q not in nodecol: S.circle(*X(q), r, "#ffffff", stroke="#a6a6a6", sw=0.18)
    SPH = {BLUE: "url(#sB)", ORNG: "url(#sO)", PBLUE: "url(#sBp)", PORNG: "url(#sOp)"}
    for q, c in nodecol.items(): S.circle(*X(q), rh, SPH.get(c, c), stroke="#333333", sw=0.12)
    return X
def heron(S, x, y, w, h, nodecol, hot):
    return lattice(S, x, y, w, h, list(range(156)), HE, heron_pos, nodecol, hot)
def wukong(S, x, y, w, h, nodecol, hot):
    c = json.load(open("numbers/wukong_chip.json"))
    E = sorted({tuple(sorted(d["qubits"])) for d in c["double_qubits"]})
    return lattice(S, x, y, w, h, list(range(180)), E, wukong_pos, nodecol, hot, r=0.3, rh=0.55)
def pairs_col(P, cs=BLUE, cm=ORNG): 
    d = {}
    for a, b in P: d[a] = cs; d[b] = cm
    return d
