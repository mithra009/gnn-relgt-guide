"""quiz with computed answers -> src/quiz.json"""
import json, random, math, numpy as np, calc as c
from helpers import f
rng = random.Random(3); Q = []
def mk(q, right, wrong, why):
    opts = [right] + wrong; rng.shuffle(opts); Q.append(dict(q=q, o=opts, a=opts.index(right), w=why))
C = 2
mk("In the toy graph, what is the self-loop degree d̃ of node C (neighbours A, B, D)?", "4", ["3", "5", "2"], "C has 3 neighbours, plus 1 for its own self-loop: 3 + 1 = 4.")
w = 1 / math.sqrt(c.dt[0] * c.dt[2])
mk("What GCN weight does the message from C to A get, 1/√(d̃_A·d̃_C)?", f(w), [f(1 / 3), f(1 / 4), f(1 / math.sqrt(7))], f"d̃_A = {int(c.dt[0])}, d̃_C = {int(c.dt[2])}, so 1/√{int(c.dt[0]*c.dt[2])} = {f(w)}.")
mk("After the sum aggregation and W₁, node C had [5, −1.2]. What does ReLU give?", "[5, 0]", ["[5, −1.2]", "[5, 1.2]", "[0, 0]"], "ReLU = max(0, ·) per coordinate: negatives become 0, positives stay.")
mk("Which statement about the 6-cycle versus two triangles is right?", "1-WL colour refinement never separates them, so a message-passing GNN cannot either", ["1-WL separates them after 2 rounds", "They differ in degree, so any GNN can separate them", "Only attention-based GNNs fail on them"], "All nodes have degree 2 and identical neighbourhood colours in every round.")
mk("With fan-outs (10, 5) in a 2-layer GraphSAGE, the maximum number of nodes in one seed's computation tree is:", str(1 + 10 + 50), ["15", "50", "500"], "1 seed + 10 sampled neighbours + 10 × 5 sampled second-hop neighbours = 61.")
mk("Why must neighbour sampling in relational deep learning be time-aware?", "To avoid temporal leakage: rows from after the seed time must not reach the model", ["To make sampling faster", "To balance the classes", "To increase the number of hops"], "A row from the label window would let the model read the answer in training, and it would be absent in production.")
mk("How many pieces does a RelGT token combine?", "5: feature, type, hop distance, relative time, subgraph PE", ["2: feature and positional encoding", "3: feature, type, time", "4: feature, type, hop, time"], "The paper decomposes each node into five elements.")
mk("In the worked example (seed c₁, T = 40), how many nodes are in the local sample, excluding the seed?", str(len(c.res["toks"]) - 1), ["3", "7", "12"], "t₁, t₂, t₄ at hop 1 and p₁, p₂, p₃ at hop 2; t₆ is in the future.")
mk("Why does RelGT resample its random structural features at every training step?", "A fixed random draw would break permutation equivariance; resampling approximately restores it", ["To make the loss smaller", "To increase the number of parameters", "To follow the time order of the rows"], "A fixed random draw would depend on the arbitrary node numbering; fresh draws every step approximately restore permutation equivariance, as the paper describes.")
mk("With K = 300 local tokens, how many attention scores does one local layer compute per seed?", str(300 * 300), ["300", "600", "4096"], "All-pair attention: 300 × 300 = 90,000.")
mk("After many GCN propagation steps without weights, what happens to the features?", "(Pᵏx)_i/√d̃_i becomes the same for all nodes (over-smoothing)", ["They grow without bound", "They alternate between two values", "They are unchanged"], "P has eigenvalue 1 with eigenvector ∝ √d̃; all other components decay.")
mk("According to the paper, the global (centroid) module is:", "helpful on some tasks and harmful on others", ["always essential", "never useful", "only used for regression"], "Its ablation shows task-dependent effects; the authors read this as local context sufficing for some targets.")
mk("Why is self-attention alone unaware of graph structure?", "It is permutation equivariant and sees tokens as an unordered set unless structure is put into the tokens", ["It only looks at neighbours", "It needs labelled edges", "It ignores features"], "Shuffling tokens just shuffles outputs, so structure must be injected (types, hops, positional encodings).")
json.dump(Q, open("../src/quiz.json", "w", encoding="utf8"), ensure_ascii=False); print(len(Q), "questions")
