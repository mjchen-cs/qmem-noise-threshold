"""Build all main-text figures: python all.py  ->  fig1.pdf ... fig5.pdf, sfigS19.pdf ... sfigS23.pdf (needs matplotlib, statsmodels, rsvg-convert, pdflatex, pdfinfo)."""
import subprocess, re, shutil, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
for c in ("fig1a.py", "fig1bcd.py", "sch.py", "panels.py", "fig10.py"): subprocess.run([sys.executable, c], check=True)
from compose import compose
def h(p):
    W, H = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", subprocess.run(["pdfinfo", p], capture_output=True, text=True).stdout).groups()); return round(180 * H / W, 2)
for n, P in {1: ["fig1a.pdf", "fig1bcd.pdf"], 2: ["a2.pdf", "p2.pdf"], 4: ["a4.pdf", "p4.pdf"], 5: ["a5.pdf", "p5.pdf"], 7: ["a7.pdf", "p7.pdf"], 8: ["a8.pdf", "p8.pdf"], 9: ["a9.pdf", "p9.pdf"]}.items(): compose(f"F{n}", [(p, h(p)) for p in P])
for n in (3, 6): shutil.copy(f"p{n}.pdf", f"F{n}.pdf")
NEW = {1: "fig1", 10: "fig2", 5: "fig3", 8: "fig4", 9: "fig5", 6: "sfigS19", 7: "sfigS20", 2: "sfigS21", 3: "sfigS22", 4: "sfigS23"}   # script number -> published figure
for n, name in NEW.items(): shutil.move(f"F{n}.pdf", name + ".pdf")
for p in __import__("glob").glob("F*.tex") + __import__("glob").glob("[ap][0-9]*.pdf") + __import__("glob").glob("a[0-9]*.svg") + __import__("glob").glob("a[0-9]*.png") + __import__("glob").glob("fig1a.*") + __import__("glob").glob("fig1bcd.*"):
    if not p.endswith(".py"): os.remove(p)
