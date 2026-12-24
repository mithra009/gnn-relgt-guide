# From graphs to the Relational Graph Transformer, by hand

A single-page, interactive guide: graph neural networks from the fundamentals (every step hand-computed) up to RelGT, the Relational Graph Transformer (Dwivedi et al., arXiv 2505.10960).

Open `index.html` (needs internet for KaTeX and the Wikimedia images).

- `tools/calc.py` computes every number shown on the page, each re-computed a second way and asserted equal.
- `tools/build.py` assembles `index.html` from `src/`.
- The RelGT walk-through is a simplified teaching version, not the authors' implementation (see the box in section 19). Official code: https://github.com/snap-stanford/relgt
