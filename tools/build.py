"""Assemble index.html from src/parts/*.html (python placeholders in angle brackets), src/eq/*.html (equation explainers),
css, js and data. The page is split into a home view and chapter views."""
import re, json, os, glob, sys, html as htmllib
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

CHAPTERS = [
 (1, "Foundations", "What a graph is, the matrices that describe it, and the symmetry every graph model must respect. Starts with a primer on reading the maths.", ["readmath", "why", "objects", "symmetry"]),
 (2, "Message passing", "How a single GNN layer works, computed by hand: sums, GCN, GraphSAGE and a first look at attention weights. Then what these layers cannot do and why deep GNNs struggle.", ["mp", "sumhand", "gcn", "sage", "gat", "express", "depth"]),
 (3, "Learning", "Training a GNN end to end with numbers: loss, gradients, update. Then how sampling makes it scale.", ["train", "scale"]),
 (4, "Relational data", "Many node types, time and the leakage trap, and how a company database becomes a graph.", ["hetero", "temporal", "rdl"]),
 (5, "Attention and transformers", "Attention computed by hand, and how transformers are adapted to graphs, including positional encodings.", ["attn", "gt"]),
 (6, "RelGT", "The Relational Graph Transformer: its tokens, attention, global centroids, a full hand-computed walk-through, a live lab, and its results and caveats.", ["relgt", "walk", "ema", "explore", "results"]),
 (7, "Reference and practice", "Formula cheat sheet, glossary, practice problems with solutions, a RelGT FAQ and design choices.", ["cheat", "glossary", "practice", "faq", "design"]),
 (8, "Check yourself", "A self-test, plus references, image credits and how this page was checked.", ["selftest", "refs"]),
]
parts = sorted(glob.glob(os.path.join(ROOT, "src", "parts", "*.html")))
body = "".join(render(open(p, encoding="utf8").read(), os.path.basename(p)) for p in parts)
body = re.sub(r"<!--TOC:.*?-->", "", body)
# equation explainers
eqdir = os.path.join(ROOT, "src", "eq"); missing = []
def eq_sub(m):
    p = os.path.join(eqdir, m.group(1) + ".html")
    if not os.path.exists(p): missing.append(m.group(1)); return ""
    return open(p, encoding="utf8").read()
body = re.sub(r"<!--EQ:(\w+)-->", eq_sub, body)
# split into sections
assert body.count("<section") == len(re.findall(r"<section id=", body)) == body.count("</section>"), "nested or unbalanced sections"
secs = {m.group(1): m.group(0) for m in re.finditer(r'<section id="(\w+)"[^>]*>.*?</section>', body, flags=re.S)}
assert set(secs) == set(["top"] + [s for ch in CHAPTERS for s in ch[3]]), (set(secs) ^ set(["top"] + [s for ch in CHAPTERS for s in ch[3]]))
def title_of(sid):
    m = re.search(r'<h2><span class="num">([^<]*)</span>(.*?)</h2>', secs[sid], flags=re.S); num, t = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
    return num, htmllib.unescape(t).strip()
ch_of = {s: ch[0] for ch in CHAPTERS for s in ch[3]}
# home view: hero + chapter list
rows = ""
for n, t, d, ids in CHAPTERS:
    rows += f'<a class="chrow" href="#/ch/{n}" data-ch="{n}"><span class="chn">{n}</span><span class="cht"><b>{t}</b><span>{d}</span><em>{len(ids)} section{"s" if len(ids) > 1 else ""}</em></span><span class="chgo">&rarr;</span></a>'
home = secs["top"].replace("</section>", f'<div class="chlist"><h2 class="chh">Chapters</h2>{rows}</div></section>')
views = f'<div class="view" id="home">{home}</div>'
for i, (n, t, d, ids) in enumerate(CHAPTERS):
    prev = CHAPTERS[i - 1] if i else None; nxt = CHAPTERS[i + 1] if i + 1 < len(CHAPTERS) else None
    nav = '<nav class="chnav">' + (f'<a href="#/ch/{prev[0]}"><span>Previous</span>{prev[0]} &middot; {prev[1]}</a>' if prev else '<a href="#/home"><span>Back to</span>All chapters</a>') + (f'<a class="next" href="#/ch/{nxt[0]}"><span>Next chapter</span>{nxt[0]} &middot; {nxt[1]}</a>' if nxt else '<a class="next" href="#/home"><span>You finished</span>Back to all chapters</a>') + "</nav>"
    views += f'<div class="view chapter" id="ch{n}" data-ch="{n}" hidden><div class="chhead"><div class="kicker">Chapter {n} of {len(CHAPTERS)}</div><div class="chtitle">{t}</div><p class="chdesc">{d}</p></div>' + "".join(secs[s] for s in ids) + nav + "</div>"
# contents overlay
toc = '<a class="home" href="#/home">Home</a>'
for n, t, d, ids in CHAPTERS:
    toc += f'<div class="grp"><a href="#/ch/{n}">Chapter {n} &middot; {t}</a></div>'
    for s in ids:
        num, tt = title_of(s); toc += f'<a href="#{s}">{num} &middot; {htmllib.escape(tt)}</a>'
CH_JSON = json.dumps({s: ch_of[s] for s in ch_of} | {"top": 0})
quiz = rd("src/quiz.json")
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Graph Neural Networks to RelGT, by hand</title>
<meta name="description" content="Graph neural networks from the fundamentals, every step hand-computed, up to the Relational Graph Transformer (RelGT).">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400..800&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<style>{rd('src/style.css')}</style></head><body><div id="prog"></div>
<header><a class="mark" href="#/home">GNN <b>&rarr;</b> RelGT</a><span id="cur"></span><button id="themebtn" title="Toggle dark / light">Dark</button><button id="menu" title="Contents (press C)">Contents</button></header>
<nav id="toc"><div class="hint">Jump to a chapter or section. Press <b>C</b> to open this, <b>Esc</b> to close.</div><div class="inner">{toc}</div></nav>
<main>{views}</main>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
<script>const DATA={rd('src/data.json')};const QUIZ={quiz};const SECCH={CH_JSON};const NCH={len(CHAPTERS)};
{rd('src/model.js').replace('if (typeof module !== "undefined") module.exports = { relgtForward, sampleNodes, wlRounds, mmul, softmaxRow };','')}
{rd('src/widgets.js')}
window.addEventListener("load", boot);</script></body></html>"""
open(os.path.join(ROOT, "index.html"), "w", encoding="utf8").write(html)
print("index.html", round(len(html) / 1024), "KB;", len(parts), "parts;", len(CHAPTERS), "chapters;", "equation fragments missing:", sorted(set(missing)) or "none")
