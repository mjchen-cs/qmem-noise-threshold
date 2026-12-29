"""Minimal SVG toolkit for publication schematics (units: mm at print size). Text markup in M(): *x* italic,
_x or _{xy} subscript, ^x or ^{xy} superscript."""
import re, subprocess
F = "Liberation Sans"
NAVY, BLUE, TEAL, VIOL, ORNG, PINK, INK, GREY = "#22315a", "#2c6fbb", "#3a9a5b", "#7b52ae", "#e5862d", "#b4508a", "#1a1a1a", "#6f6f6f"

def M(s):
    out, i = [], 0
    def grab(j):
        if j < len(s) and s[j] == "{":
            k = s.index("}", j); return s[j + 1:k], k + 1
        return s[j], j + 1
    italic = False
    while i < len(s):
        c = s[i]
        if c == "\\":
            out.append({"<": "&lt;", ">": "&gt;", "&": "&amp;"}.get(s[i + 1], s[i + 1])); i += 2
        elif c == "*":
            italic = not italic; out.append('<tspan font-style="italic">' if italic else "</tspan>"); i += 1
        elif c in "_^":
            body, i = grab(i + 1)
            body = M(body)
            out.append(f'<tspan baseline-shift="{"sub" if c == "_" else "super"}" font-size="68%">{body}</tspan>')
        else:
            out.append({"<": "&lt;", ">": "&gt;", "&": "&amp;"}.get(c, c)); i += 1
    if italic: out.append("</tspan>")
    return "".join(out)

class SVG:
    def __init__(s, w, h):
        s.w, s.h, s.o = w, h, []
        s.o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">')
        s.o.append('<defs>')
        s.o.append('<filter id="shadow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur in="SourceAlpha" stdDeviation="0.4"/>'
                   '<feOffset dx="0.3" dy="0.4"/><feComponentTransfer><feFuncA type="linear" slope="0.13"/></feComponentTransfer>'
                   '<feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter>')
        s.o.append('<marker id="arr" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="3.2" markerHeight="3.2" orient="auto">'
                   '<path d="M0,0 L6,3 L0,6 z" fill="#4b5563"/></marker>')
        s.ndefs = len(s.o)
    def lin(s, gid, c0, c1, x2=1, y2=1):
        s.o.insert(s.ndefs, f'<linearGradient id="{gid}" x1="0" y1="0" x2="{x2}" y2="{y2}"><stop offset="0" stop-color="{c0}"/><stop offset="1" stop-color="{c1}"/></linearGradient>'); s.ndefs += 1
    def rad(s, gid, c):
        s.o.insert(s.ndefs, f'<radialGradient id="{gid}" cx="0.35" cy="0.32" r="0.75"><stop offset="0" stop-color="#ffffff"/>'
                   f'<stop offset="0.3" stop-color="{c}" stop-opacity="0.8"/><stop offset="1" stop-color="{c}"/></radialGradient>'); s.ndefs += 1
    def raw(s, x): s.o.append(x)
    def text(s, x, y, t, size=2.4, anchor="middle", weight="normal", fill=INK, mono=False, rot=None):
        fam = "Liberation Mono" if mono else F
        tr = f' transform="rotate({rot} {x:.2f} {y:.2f})"' if rot is not None else ""
        s.o.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{fam}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{M(t)}</text>')
    def rect(s, x, y, w, h, fill, rx=1.6, stroke="none", sw=0.25, shadow=False, op=1):
        sh = ''  if shadow else ""
        s.o.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"{sh}/>')
    def line(s, x1, y1, x2, y2, c="#3b4252", w=0.3, dash=None, arrow=False, op=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""; a = ' marker-end="url(#arr)"' if arrow else ""
        s.o.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}" stroke-opacity="{op}"{d}{a}/>')
    def path(s, d, c="#3b4252", w=0.3, fill="none", dash=None, arrow=False, op=1):
        dd = f' stroke-dasharray="{dash}"' if dash else ""; a = ' marker-end="url(#arr)"' if arrow else ""
        s.o.append(f'<path d="{d}" fill="{fill}" stroke="{c}" stroke-width="{w}" stroke-opacity="{op}"{dd}{a}/>')
    def circle(s, x, y, r, fill, stroke="none", sw=0.2, shadow=False):
        sh = ''  if shadow else ""
        s.o.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{sh}/>')
    def meter(s, x, y, w=6.0, h=4.4, face="#ffffff", op=0.12, stroke="#b9ccff", needle="#ffd166", arc="#ffffff"):
        s.rect(x - w / 2, y - h / 2, w, h, face, rx=0.8, stroke=stroke, sw=0.25, op=op)
        r = 0.36 * w
        s.path(f"M{x - r:.2f},{y + 1.1:.2f} A{r:.2f},{r:.2f} 0 0 1 {x + r:.2f},{y + 1.1:.2f}", c=arc, w=0.32)
        s.line(x, y + 1.1, x + 0.55 * r, y + 1.1 - 0.85 * r, c=needle, w=0.38)
    def save(s, stem, dpi=300):
        s.o.insert(s.ndefs, '</defs>'); s.o.append('</svg>')
        open(stem + ".svg", "w").write("\n".join(s.o))
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", stem + ".pdf", stem + ".svg"], check=True)
        subprocess.run(["rsvg-convert", "-f", "png", "-d", str(dpi), "-p", str(dpi), "-o", stem + ".png", stem + ".svg"], check=True)
