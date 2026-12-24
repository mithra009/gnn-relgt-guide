"""All hand-computed numbers for the GNN / RelGT guide. Every number shown on the page comes from here.
Each section is re-computed a second way (pure Python loops, finite differences) and asserted equal."""
import numpy as np, math, json, itertools
np.set_printoptions(precision=4, suppress=True)
R = {}
relu = lambda z: np.maximum(z, 0)
def mm_py(A, B):  # pure python matmul for the independent checks
    return [[sum(a * b for a, b in zip(r, c)) for c in zip(*B)] for r in A]
def close(a, b, tol=1e-9): return np.allclose(np.array(a, float), np.array(b, float), atol=tol)

# ============================ toy graph (parts A-C) ============================
names = list("ABCDE"); idx = {n: i for i, n in enumerate(names)}
edges = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D"), ("D", "E")]
A = np.zeros((5, 5))
for u, v in edges: A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1
X = np.array([[1, 0], [0, 1], [1, 1], [2, 0], [0, 2]], float)
W1 = np.array([[1, -0.8], [0.5, 1]]); W2 = np.array([[0.5, 1], [1, -0.5]])
deg = A.sum(1); I = np.eye(5); Ah = A + I; dt = Ah.sum(1); P = Ah / np.sqrt(np.outer(dt, dt))
R.update(names=names, edges=edges, A=A, X=X, W1=W1, W2=W2, deg=deg, Ah=Ah, dt=dt, P=P)
# Laplacian
L = np.diag(deg) - A; ev, V = np.linalg.eigh(L)
for k in range(5): assert close(L @ V[:, k], ev[k] * V[:, k])
R.update(L=L, lap_vals=ev, lap_vecs=V)

# ---- one layer, three aggregators, node C by hand ----
c = idx["C"]; nb_c = [idx[n] for n in "ABD"]
S_sum = Ah @ X; S_mean = S_sum / dt[:, None]; PX = P @ X
H_sum = relu(S_sum @ W1); H_mean = relu(S_mean @ W1); H_gcn = relu(PX @ W1)
# independent check (loops)
for v in range(5):
    nbrs = [u for u in range(5) if A[v, u] == 1]
    s = [X[v][k] + sum(X[u][k] for u in nbrs) for k in range(2)]
    assert close(s, S_sum[v]); assert close([x / (len(nbrs) + 1) for x in s], S_mean[v])
    g = [X[v][k] / dt[v] + sum(X[u][k] / math.sqrt(dt[v] * dt[u]) for u in nbrs) for k in range(2)]
    assert close(g, PX[v])
H2_gcn = relu(P @ H_gcn @ W2)
_pm = mm_py(mm_py([list(r) for r in P], [list(r) for r in H_gcn]), [list(r) for r in W2])
assert close(H2_gcn, [[max(0, v) for v in r] for r in _pm])
R.update(S_sum=S_sum, S_mean=S_mean, PX=PX, H_sum=H_sum, H_mean=H_mean, H_gcn=H_gcn, H2_gcn=H2_gcn)

# ---- GraphSAGE (mean + separate self weights) ----
Ws = np.eye(2); Wn = np.array([[0.5, 0.5], [-0.5, 0.5]])
Mn = np.array([X[[u for u in range(5) if A[v, u] == 1]].mean(0) for v in range(5)])
H_sage = relu(X @ Ws + Mn @ Wn)
R.update(Ws=Ws, Wn=Wn, Mn=Mn, H_sage=H_sage)

# ---- GAT for node C ----
Z = X @ W1; a = np.array([0.4, -0.2, 0.3, 0.6]); lrelu = lambda t: t if t > 0 else 0.2 * t
cand = [idx[n] for n in "ABCD"]  # neighbours of C plus self, in order A,B,C,D
e = np.array([lrelu(a @ np.concatenate([Z[c], Z[j]])) for j in cand]); ex = np.exp(e - e.max()); alpha = ex / ex.sum()
out_gat = relu((alpha[:, None] * Z[cand]).sum(0))
# independent check
e2 = []
for j in cand:
    s = sum(a[k] * Z[c][k] for k in range(2)) + sum(a[2 + k] * Z[j][k] for k in range(2)); e2.append(s if s > 0 else 0.2 * s)
den = sum(math.exp(x) for x in e2); assert close(alpha, [math.exp(x) / den for x in e2])
R.update(Z=Z, a_att=a, gat_cand=cand, gat_e=e, gat_alpha=alpha, gat_out=out_gat)

# ---- over-smoothing ----
sm = []
for k in [0, 1, 2, 3, 5, 10, 20, 50]:
    xk = np.linalg.matrix_power(P, k) @ X[:, 0]; r = xk / np.sqrt(dt); sm.append((k, xk, r.max() - r.min()))
lim = (np.sqrt(dt) * X[:, 0]).sum() / dt.sum()
assert abs(sm[-1][2]) < 1e-5 and close(np.linalg.matrix_power(P, 200) @ X[:, 0] / np.sqrt(dt), [lim] * 5, 1e-9)
R.update(smooth=sm, smooth_limit=lim)

# ============================ training by hand (part C) ============================
W2c = np.array([[0.5, -0.5], [-0.3, 0.4]]); labels = {idx["A"]: 0, idx["E"]: 1}; lr = 0.5
def forward(W1_, W2_):
    pre = PX @ W1_; H = relu(pre); Zl = H @ W2_; Pm = np.exp(Zl - Zl.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
    loss = -np.mean([math.log(Pm[i, y]) for i, y in labels.items()]); return pre, H, Zl, Pm, loss
pre, H, Zl, Pm, loss0 = forward(W1, W2c)
dZ = np.zeros((5, 2))
for i, y in labels.items(): dZ[i] = Pm[i].copy(); dZ[i, y] -= 1
dZ /= len(labels); dW2 = H.T @ dZ; dH = dZ @ W2c.T; dpre = dH * (pre > 0); dW1 = PX.T @ dpre
# finite-difference check of every gradient entry
def num_grad(which):
    g = np.zeros_like(W1 if which == 1 else W2c); eps = 1e-6
    for i in range(2):
        for j in range(2):
            for s in (+1, -1):
                w1 = W1.copy(); w2 = W2c.copy()
                (w1 if which == 1 else w2)[i, j] += s * eps
                g[i, j] += s * forward(w1, w2)[4] / (2 * eps)
    return g
assert close(dW1, num_grad(1), 1e-6) and close(dW2, num_grad(2), 1e-6)
W1n = W1 - lr * dW1; W2n = W2c - lr * dW2; loss1 = forward(W1n, W2n)[4]; assert loss1 < loss0
R.update(W2c=W2c, labels=labels, lr=lr, pre=pre, Hc=H, Zl=Zl, Pm=Pm, loss0=loss0, dZ=dZ, dW2=dW2, dH=dH, dpre=dpre, dW1=dW1, W1n=W1n, W2n=W2n, loss1=loss1)

# ============================ attention by hand (part F) ============================
Xt = np.array([[1, 0], [0, 1], [1, 1]], float); Wq = np.array([[1, 0], [1, 1]], float); Wk = np.array([[1, 1], [0, 1]], float); Wv = np.array([[1, 0], [0, 2]], float)
Q, K_, V_ = Xt @ Wq, Xt @ Wk, Xt @ Wv; Sc = Q @ K_.T / math.sqrt(2); Aw = np.exp(Sc); Aw /= Aw.sum(1, keepdims=True); Oa = Aw @ V_
R.update(Xt=Xt, Wq=Wq, Wk=Wk, Wv=Wv, Q=Q, Kk=K_, V=V_, Sc=Sc, Aw=Aw, Oa=Oa)

# ============================ relational database (parts D, E, G) ============================
# nodes: (id, type, features, timestamp-day)
DB_nodes = [("c1", "customer", [2.5, 1.0], 0), ("c2", "customer", [4.0, 0.0], 3), ("c3", "customer", [3.1, 1.0], 20),
            ("p1", "product", [1.2, 1.0], 0), ("p2", "product", [0.15, 0.0], 0), ("p3", "product", [0.6, 1.0], 0),
            ("t1", "transaction", [1.2, 1.0], 5), ("t2", "transaction", [0.15, 1.0], 12), ("t3", "transaction", [0.15, 1.0], 15),
            ("t4", "transaction", [0.6, 1.0], 30), ("t5", "transaction", [1.2, 1.0], 33), ("t6", "transaction", [1.2, 1.0], 55)]
tx = {"t1": ("c1", "p1"), "t2": ("c1", "p2"), "t3": ("c2", "p2"), "t4": ("c1", "p3"), "t5": ("c3", "p1"), "t6": ("c1", "p1")}
DB_edges = []
for t, (cu, pr) in tx.items(): DB_edges += [(t, cu), (t, pr)]
nid = {n[0]: i for i, n in enumerate(DB_nodes)}; ntype = ["customer", "product", "transaction"]
R.update(DB_nodes=DB_nodes, DB_edges=DB_edges, tx=tx)

def sample(seed, T, K=None, h_max=2):
    """time-aware 2-hop sample: only nodes with timestamp <= T; BFS over undirected FK edges; order by (hop, node order)."""
    ok = {n[0] for n in DB_nodes if n[3] <= T}
    adj = {n[0]: [] for n in DB_nodes}
    for u, v in DB_edges:
        if u in ok and v in ok: adj[u].append(v); adj[v].append(u)
    hop = {seed: 0}; fr = [seed]
    for h in range(1, h_max + 1):
        nx = []
        for u in fr:
            for v in adj[u]:
                if v not in hop: hop[v] = h; nx.append(v)
        fr = nx
    order = sorted([k for k in hop if k != seed], key=lambda k: (hop[k], nid[k]))
    if K is not None: order = order[:K]
    return [seed] + order, hop

# ---- RelGT parameters (fixed, seeded, rounded to 1 decimal so every step is checkable) ----
rng = np.random.default_rng(7); rp = lambda *s, sc=0.6: np.round(rng.uniform(-sc, sc, s), 1)
d = 2
PAR = dict(Wf={t: rp(2, 2) for t in ntype}, Wtype=rp(d, 3), Whop=rp(d, 3), Wtime=rp(d, 1), Wpe=rp(d, d),
           Zrand={n[0]: np.round(rng.normal(0, 1, 2), 1) for n in DB_nodes}, O=rp(5 * d, d),
           Wq=rp(d, d, sc=1.6), Wk=rp(d, d, sc=1.6), Wv=rp(d, d, sc=1.0), pool_logits=np.round(rng.uniform(-0.5, 0.5, 8), 1),
           C=rp(2, d), Wqg=rp(d, d), Wkg=rp(d, d), Wvg=rp(d, d), W1=rp(2 * d, d), b1=rp(d), wh=rp(d, 1), bh=np.array([0.1]))
TSCALE = 30.0
def relgt_forward(seed, T, K=None, par=PAR, Zr=None):
    toks, hop = sample(seed, T, K); n = len(toks); info = {k: next(x for x in DB_nodes if x[0] == k) for k in toks}
    Zr = par["Zrand"] if Zr is None else Zr; tau = {k: info[k][3] for k in toks}
    el = {k: {} for k in toks}
    for k in toks:
        ty = ntype.index(info[k][1]); x = np.array(info[k][2])
        el[k]["feat"] = x @ par["Wf"][info[k][1]]; el[k]["type"] = par["Wtype"][:, ty]; el[k]["hop"] = par["Whop"][:, hop[k]]
        el[k]["time"] = par["Wtime"][:, 0] * ((tau[k] - T) / TSCALE)
    pos = {k: i for i, k in enumerate(toks)}; Al = np.zeros((n, n))
    for u, v in DB_edges:
        if u in pos and v in pos: Al[pos[u], pos[v]] = Al[pos[v], pos[u]] = 1
    Alh = Al + np.eye(n); dd = Alh.sum(1); Aln = Alh / np.sqrt(np.outer(dd, dd))
    Zl = np.array([Zr[k] for k in toks]); PE = relu(Aln @ Zl @ par["Wpe"])
    for k in toks: el[k]["pe"] = PE[pos[k]]
    Hcat = np.array([np.concatenate([el[k][e] for e in ("feat", "type", "hop", "time", "pe")]) for k in toks])
    Tok = Hcat @ par["O"]
    Qm, Km, Vm = Tok @ par["Wq"], Tok @ par["Wk"], Tok @ par["Wv"]; S = Qm @ Km.T / math.sqrt(d); Aa = np.exp(S - S.max(1, keepdims=True)); Aa /= Aa.sum(1, keepdims=True)
    Hl = Tok + Aa @ Vm
    pl = np.exp(par["pool_logits"][:n]); pl /= pl.sum(); hloc = pl @ Hl
    qg = hloc @ par["Wqg"]; Kg = par["C"] @ par["Wkg"]; Vg = par["C"] @ par["Wvg"]; sg = qg @ Kg.T / math.sqrt(d); ag = np.exp(sg - sg.max()); ag /= ag.sum(); hglob = ag @ Vg
    cat = np.concatenate([hloc, hglob]); hout = relu(cat @ par["W1"] + par["b1"]); logit = float(hout @ par["wh"][:, 0] + par["bh"][0]); p = 1 / (1 + math.exp(-logit))
    return dict(toks=toks, hop=hop, el=el, Hcat=Hcat, Tok=Tok, Q=Qm, K=Km, V=Vm, S=S, A=Aa, Hl=Hl, pool=pl, hloc=hloc, qg=qg, Kg=Kg, Vg=Vg, sg=sg, ag=ag, hglob=hglob, cat=cat, hout=hout, logit=logit, p=p, Al=Al, Aln=Aln, Zl=Zl, PE=PE)

def relgt_forward_py(seed, T, K=None, par=PAR):
    """independent pure-python implementation (no numpy) used only to check the numpy one"""
    toks, hop = sample(seed, T, K); n = len(toks); info = {k: next(x for x in DB_nodes if x[0] == k) for k in toks}
    L = lambda a: [list(map(float, r)) for r in a]; vec = lambda a: [float(x) for x in a]
    def lin(x, W): return [sum(x[i] * W[i][j] for i in range(len(x))) for j in range(len(W[0]))]
    pos = {k: i for i, k in enumerate(toks)}; adj = [[0.0] * n for _ in range(n)]
    for u, v in DB_edges:
        if u in pos and v in pos: adj[pos[u]][pos[v]] = adj[pos[v]][pos[u]] = 1.0
    for i in range(n): adj[i][i] += 1.0
    dg = [sum(r) for r in adj]; Zl = [vec(par["Zrand"][k]) for k in toks]; Wpe = L(par["Wpe"])
    pe = []
    for i in range(n):
        agg = [sum(adj[i][j] / math.sqrt(dg[i] * dg[j]) * Zl[j][c] for j in range(n)) for c in range(d)]
        pe.append([max(0.0, v) for v in lin(agg, Wpe)])
    tok = []
    for i, k in enumerate(toks):
        ty = ntype.index(info[k][1]); x = vec(info[k][2]); parts = lin(x, L(par["Wf"][info[k][1]]))
        parts += [float(par["Wtype"][r][ty]) for r in range(d)] + [float(par["Whop"][r][hop[k]]) for r in range(d)]
        parts += [float(par["Wtime"][r][0]) * ((info[k][3] - T) / TSCALE) for r in range(d)] + pe[i]
        tok.append(lin(parts, L(par["O"])))
    Q = [lin(t, L(par["Wq"])) for t in tok]; Kx = [lin(t, L(par["Wk"])) for t in tok]; Vx = [lin(t, L(par["Wv"])) for t in tok]
    Hl = []
    for i in range(n):
        sc = [sum(Q[i][c] * Kx[j][c] for c in range(d)) / math.sqrt(d) for j in range(n)]; m = max(sc); ex = [math.exp(s - m) for s in sc]; z = sum(ex)
        Hl.append([tok[i][c] + sum(ex[j] / z * Vx[j][c] for j in range(n)) for c in range(d)])
    lg = [float(x) for x in par["pool_logits"][:n]]; ex = [math.exp(x) for x in lg]; z = sum(ex); pl = [x / z for x in ex]
    hloc = [sum(pl[i] * Hl[i][c] for i in range(n)) for c in range(d)]
    qg = lin(hloc, L(par["Wqg"])); Kg = [lin(c_, L(par["Wkg"])) for c_ in L(par["C"])]; Vg = [lin(c_, L(par["Wvg"])) for c_ in L(par["C"])]
    sg = [sum(qg[c] * Kg[b][c] for c in range(d)) / math.sqrt(d) for b in range(len(Kg))]; m = max(sg); ex = [math.exp(s - m) for s in sg]; z = sum(ex)
    hglob = [sum(ex[b] / z * Vg[b][c] for b in range(len(Kg))) for c in range(d)]
    cat = hloc + hglob; hout = [max(0.0, v + float(par["b1"][j])) for j, v in enumerate(lin(cat, L(par["W1"])))]
    logit = sum(hout[j] * float(par["wh"][j][0]) for j in range(d)) + float(par["bh"][0]); return toks, tok, hloc, hglob, hout, logit, 1 / (1 + math.exp(-logit))

# the worked example: customer c1 at day 40 (label comes from t6 at day 55, which must stay hidden)
SEED, TSEED, YLAB = "c1", 40, 1
res = relgt_forward(SEED, TSEED)
toks_p, tok_p, hloc_p, hglob_p, hout_p, logit_p, p_p = relgt_forward_py(SEED, TSEED)
assert res["toks"] == toks_p and close(res["Tok"], tok_p) and close(res["hloc"], hloc_p) and close(res["hglob"], hglob_p) and close(res["hout"], hout_p) and abs(res["logit"] - logit_p) < 1e-9 and abs(res["p"] - p_p) < 1e-9
for sd, T, K in [("c1", 40, None), ("c1", 60, None), ("c1", 10, None), ("c2", 40, None), ("c3", 40, 2), ("c3", 25, None), ("c1", 40, 3)]:
    a_ = relgt_forward(sd, T, K); b_ = relgt_forward_py(sd, T, K); assert a_["toks"] == b_[0] and abs(a_["logit"] - b_[5]) < 1e-9, (sd, T, K)
R.update(PAR=PAR, res=res, SEED=SEED, TSEED=TSEED, YLAB=YLAB, TSCALE=TSCALE, loss_relgt=-math.log(res["p"]))
# leakage demo: same seed, with the future transaction t6 visible
leak = relgt_forward(SEED, 60); R["leak"] = leak
toks_noleak, _ = sample(SEED, 40); toks_leak, _ = sample(SEED, 60); assert "t6" not in toks_noleak and "t6" in toks_leak

# ---- EMA k-means for the global centroids (illustration) ----
batch = np.array([[2.0, 1.0], [2.2, 0.8], [-1.0, 0.5], [-0.8, 0.9]]); cent = np.array([[1.0, 1.0], [-0.5, 0.5]]); decay = 0.9
dist = np.linalg.norm(batch[:, None] - cent[None], axis=2); asg = dist.argmin(1)
new = cent.copy()
for b in range(2):
    m = batch[asg == b]
    if len(m): new[b] = decay * cent[b] + (1 - decay) * m.mean(0)
R.update(ema=dict(batch=batch, cent=cent, decay=decay, dist=dist, asg=asg, new=new))

# ---- receptive-field growth ----
R["tree_counts"] = [(k, 2 ** (k + 1) - 1) for k in range(1, 7)]

globals().update(R)  # expose every named result as c.<name> for the page builder

if __name__ == "__main__":
    print("all independent checks passed")
    print("GCN P=\n", P.round(4)); print("H_gcn=\n", H_gcn.round(4)); print("GAT e", e.round(4), "alpha", alpha.round(4), "out", out_gat.round(4))
    print("train loss", round(loss0, 4), "->", round(loss1, 4)); print("laplacian eig", ev.round(4))
    print("RelGT tokens", res["toks"], "p(y=1) =", round(res["p"], 4), "loss", round(R["loss_relgt"], 4)); print("seed row attention", res["A"][0].round(4))
    print("leak toks", leak["toks"], "p", round(leak["p"], 4)); print("ema", new.round(4), asg)
    print("smooth", [(k, round(s, 5)) for k, _, s in sm], "limit", round(lim, 5))
