"""Assemble index.html from src/parts/*.html ({{python expr}} placeholders), css, js, data."""
import re, json, os, glob, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, helpers as H, calc as c
from helpers import *
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rd = lambda p: open(os.path.join(ROOT, p), encoding="utf8").read()
env = {k: getattr(H, k) for k in dir(H) if not k.startswith("_")}; env.update(c=c, np=np, H=H)
def render(txt, name):
    def sub(m):
        try: return str(eval(m.group(1), env))
        except Exception as e: raise SystemExit(f"{name}: placeholder failed: {m.group(1)[:80]!r}: {e}")
    return re.sub(r"⟦(.*?)⟧", sub, txt, flags=re.S)
# guards for statements that are written in words in the text
assert int(c.gat_alpha.argmax()) == 1 and int(c.gat_alpha.argmin()) == 3, "GAT prose (most B, least D) no longer true"
assert c.loss1 < c.loss0 and (c.H_sum[2][1] == 0) and c.S_sum[2].tolist() == [4, 2]
parts = sorted(glob.glob(os.path.join(ROOT, "src", "parts", "*.html")))
body = "".join(render(open(p, encoding="utf8").read(), os.path.basename(p)) for p in parts)
toc = "".join(re.findall(r"<!--TOC:(.*?)-->", body)); body = re.sub(r"<!--TOC:.*?-->", "", body)
quiz = rd("src/quiz.json")
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Graph Neural Networks to RelGT, by hand</title>
<meta name="description" content="Graph neural networks from the fundamentals, every step hand-computed, up to the Relational Graph Transformer (RelGT).">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<style>{rd('src/style.css')}</style></head><body><div id="prog"></div>
<header><span class="mark">GNN <b>&rarr;</b> RelGT</span><span id="cur"></span><button id="themebtn" title="Toggle dark / light">Dark</button><button id="menu" title="Contents (press C)">Contents</button></header>
<nav id="toc"><div class="hint">Jump to a section. Press <b>C</b> to open this, <b>Esc</b> to close.</div><div class="inner">{toc}</div></nav>
<main>{body}</main>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
<script>const DATA={rd('src/data.json')};const QUIZ={quiz};
{rd('src/model.js').replace('if (typeof module !== "undefined") module.exports = { relgtForward, sampleNodes, wlRounds, mmul, softmaxRow };','')}
{rd('src/widgets.js')}
window.addEventListener("load", boot);</script></body></html>"""
open(os.path.join(ROOT, "index.html"), "w", encoding="utf8").write(html)
print("index.html", round(len(html) / 1024), "KB;", len(parts), "parts")
