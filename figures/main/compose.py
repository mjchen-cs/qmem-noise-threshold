"""Stack panel PDFs vertically into one figure PDF (vector) with LaTeX; usage: compose(out, [(pdf, height_mm), ...])."""
import subprocess, os
def compose(out, parts, width=180, gap=1.5):
    H = sum(h for _, h in parts) + gap * (len(parts) - 1)
    body = "\n".join(f"\\noindent\\includegraphics[width={width}mm,height={h}mm]{{{p}}}\\\\[{gap}mm]" for p, h in parts)
    tex = (f"\\documentclass{{article}}\\usepackage[paperwidth={width}mm,paperheight={H + 0.5}mm,margin=0mm]{{geometry}}"
           f"\\usepackage{{graphicx}}\\pagestyle{{empty}}\\setlength{{\\parindent}}{{0pt}}\\begin{{document}}{body}\\end{{document}}")
    open(out + ".tex", "w").write(tex)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", out + ".tex"], stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", out + ".pdf", out], check=True)
    for ext in (".aux", ".log"): 
        if os.path.exists(out + ext): os.remove(out + ext)
