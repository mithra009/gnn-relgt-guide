import json, numpy as np
import calc
from calc import *
def tolist(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, dict): return {k: tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tolist(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    return o
D = dict(names=names, edges=edges, A=A, X=X, W1=W1, P=P, dt=dt, DB_nodes=DB_nodes, DB_edges=DB_edges, ntype=ntype, PAR=PAR, TSCALE=TSCALE, limit=R['smooth_limit'])
json.dump(tolist(D), open("../src/data.json", "w"))
grid = [("c1", 40, None), ("c1", 60, None), ("c1", 10, None), ("c2", 40, None), ("c3", 40, 2), ("c3", 25, None), ("c1", 40, 3), ("c2", 70, None), ("c1", 0, None)]
exp = []
for sd, T, K in grid:
    r = relgt_forward(sd, T, K)
    exp.append(dict(seed=sd, T=T, K=K, toks=r["toks"], logit=r["logit"], p=r["p"], A=tolist(r["A"]), tok=tolist(r["Tok"]), hloc=tolist(r["hloc"]), hglob=tolist(r["hglob"])))
json.dump(exp, open("expected_relgt.json", "w"))
print("exported", len(exp), "cases")
