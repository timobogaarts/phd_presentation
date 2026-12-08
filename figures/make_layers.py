"""The graph paper's cottax layers figure (~/graph_paper/figures/layers/layers.tex) for the deck, with the
conditional-node type `relational` shown as `algebraic` (author, 2026-12-08; the package is still called
relational). Reads the paper's fragment, never edits it; writes figures/part3/cottax_layers.svg.
Needs pdflatex (tikz, lmodern) and pdftocairo."""
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path.home() / "graph_paper" / "figures" / "layers" / "layers.tex"
OUT = HERE / "part3" / "cottax_layers.svg"
WRAPPER = r"""\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}\usepackage{xcolor}\usepackage{tikz}
\usetikzlibrary{arrows.meta, shapes.geometric, shapes.symbols, positioning, fit, calc, patterns.meta}
\begin{document}%
\input{layers.tex}%
\end{document}
"""

text = SRC.read_text()
old = r"{\pk{relational}}"
assert text.count(old) == 1, "the paper's layers.tex changed: no single relational node"
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "layers.tex").write_text(text.replace(old, r"{\pk{algebraic}}"))
    (tmp / "wrap.tex").write_text(WRAPPER)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "wrap.tex"], cwd=tmp, check=True,
                   capture_output=True)
    subprocess.run(["pdftocairo", "-svg", str(tmp / "wrap.pdf"), str(OUT)], check=True)
print(OUT)
