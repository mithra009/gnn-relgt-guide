"""Formatting helpers and hand-trace builders. Every number is read from calc.py results; nothing is typed by hand."""
import math, numpy as np
import calc as c
from calc import idx, names, ntype, DB_nodes, tx

def f(x, nd=4):
    s = f"{float(x):.{nd}f}"
    if "." in s: s = s.rstrip("0").rstrip(".")   # only strip zeros after a decimal point (40 must stay 40)
    return "0" if s in ("-0", "") else s
def bm(M, nd=4): return r"\begin{bmatrix}" + r" \\ ".join(" & ".join(f(v, nd) for v in r) for r in np.atleast_2d(M)) + r"\end{bmatrix}"
def rv(v, nd=4): return bm([list(v)], nd)
def vl(v, nd=4): return "[" + ", ".join(f(x, nd) for x in v) + "]"
def im(s): return r"\(" + s + r"\)"
def dm(s): return r"\[" + s + r"\]"
def sgn(x, nd=4): return f"({f(x, nd)})" if x < 0 else f(x, nd)
def vec_lin(v, W):
    """[a,b] W with the arithmetic written out"""
    cols = []
    for j in range(W.shape[1]):
        terms = " + ".join(f"{sgn(v[i])}\\cdot{sgn(W[i][j])}" for i in range(len(v)))
        cols.append(f"{terms} = {f(sum(v[i] * W[i][j] for i in range(len(v))))}")
    return cols
def lin_trace(v, W, label="W"):
    r = np.array(v) @ W
    return dm(rv(v) + label + " = " + rv(r) + r"\quad\text{since}\quad " + r",\ ".join(vec_lin(v, W)))
def table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="t {cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
def chip(n):
    t = next(x[1] for x in DB_nodes if x[0] == n); k = {"customer": "cust", "product": "prod", "transaction": "tx"}[t]
    return f'<span class="chip {k}">{n}</span>'

C = idx["C"]; NB_C = [idx[n] for n in "ABD"]
def trace_sum_C():
    xs = " + ".join(rv(c.X[i]) for i in [C] + NB_C)
    tot = c.S_sum[C]
    return dm(r"\mathbf{s}_C=" + xs + "=" + rv(tot)) + lin_trace(tot, c.W1, r"\,W_1") + dm(r"\mathbf{h}'_C=\mathrm{ReLU}\left(" + rv(tot @ c.W1) + r"\right)=" + rv(c.H_sum[C]))
def trace_mean_C():
    return dm(r"\mathbf{m}_C=\tfrac{1}{" + f(c.dt[C]) + "}" + rv(c.S_sum[C]) + "=" + rv(c.S_mean[C])) + lin_trace(c.S_mean[C], c.W1, r"\,W_1") + dm(r"\mathbf{h}'_C=" + rv(c.H_mean[C]))
def trace_gcn_C():
    parts = []
    for j in [C] + NB_C:
        parts.append(r"\frac{1}{\sqrt{" + f(c.dt[C]) + r"\cdot" + f(c.dt[j]) + r"}}" + rv(c.X[j]))
    wts = [1 / math.sqrt(c.dt[C] * c.dt[j]) for j in [C] + NB_C]
    return dm(r"(\hat{A}_{\text{norm}}X)_C=" + "+".join(parts)) + dm("=" + "+".join(f"{f(w)}\\cdot" + rv(c.X[j]) for w, j in zip(wts, [C] + NB_C)) + "=" + rv(c.PX[C])) + lin_trace(c.PX[C], c.W1, r"\,W_1") + dm(r"\mathbf{h}'_C=" + rv(c.H_gcn[C]))
def gat_rows():
    rows = []
    for k, j in enumerate(c.gat_cand):
        zc, zj = c.Z[C], c.Z[j]; raw = float(c.a_att @ np.concatenate([zc, zj]))
        rows.append([names[j] + (" (self)" if j == C else ""), vl(zj), f(raw), f(c.gat_e[k]), f(math.exp(c.gat_e[k])), f(c.gat_alpha[k])])
    return table(["neighbour j", "z<sub>j</sub> = x<sub>j</sub>W", "a<sup>T</sup>[z<sub>C</sub>‖z<sub>j</sub>]", "e<sub>Cj</sub> = LeakyReLU", "exp(e)", "α<sub>Cj</sub>"], rows)

def smooth_rows():
    return table(["k", "x⁽ᵏ⁾ = P<sup>k</sup>x  (first feature)", "spread (max − min) of x⁽ᵏ⁾ᵢ/√d̃ᵢ"], [[k, vl(xk), f(s, 6)] for k, xk, s in c.smooth])
def lap_table():
    rows = [[f(c.lap_vals[k], 4)] + [f(c.lap_vecs[i, k], 4) for i in range(5)] for k in range(5)]
    return table(["λ", *[f"v({n})" for n in names]], rows)

def train_tables():
    t1 = table(["node", "PX row", "pre-activation  PXW₁", "H = ReLU(pre)"], [[names[i], vl(c.PX[i]), vl(c.pre[i]), vl(c.Hc[i])] for i in range(5)])
    t2 = table(["node", "logits  Z = H W₂", "softmax probabilities", "label"], [[names[i], vl(c.Zl[i]), vl(c.Pm[i]), (c.labels[i] if i in c.labels else "–")] for i in range(5)])
    return t1, t2

def attn_tables():
    t = table(["token", "x", "q = xW<sub>Q</sub>", "k = xW<sub>K</sub>", "v = xW<sub>V</sub>"], [[f"t{i+1}", vl(c.Xt[i]), vl(c.Q[i]), vl(c.Kk[i]), vl(c.V[i])] for i in range(3)])
    s = table(["", "t1", "t2", "t3"], [[f"q{i+1}·k/√2"] + [f(c.Sc[i][j]) for j in range(3)] for i in range(3)])
    w = table(["", "t1", "t2", "t3"], [[f"α row {i+1}"] + [f(c.Aw[i][j]) for j in range(3)] + [] for i in range(3)])
    o = table(["token", "output = Σ α v"], [[f"t{i+1}", vl(c.Oa[i])] for i in range(3)])
    return t, s, w, o

# ---------------- hetero / temporal ----------------
def db_tables():
    cust = table(["id", "age", "premium", "signup day"], [[chip(n[0]), f(n[2][0] * 10, 0), int(n[2][1]), n[3]] for n in DB_nodes if n[1] == "customer"])
    prod = table(["id", "price", "electronics", "created day"], [[chip(n[0]), f(n[2][0] * 100, 0), int(n[2][1]), n[3]] for n in DB_nodes if n[1] == "product"])
    trn = table(["id", "customer (FK)", "product (FK)", "day", "amount"], [[chip(n[0]), chip(tx[n[0]][0]), chip(tx[n[0]][1]), n[3], f(n[2][0] * 100, 0)] for n in DB_nodes if n[1] == "transaction"])
    return cust, prod, trn

# R-GCN style update for c1 at T=40, written out
SELF_C = np.array([[0.4, -0.2], [0.1, 0.5]]); REL_TC = np.array([[0.6, 0.0], [0.2, 0.3]])
def hetero_trace():
    nbr = [t for t in ("t1", "t2", "t4")]; X_t = np.array([next(n[2] for n in DB_nodes if n[0] == t) for t in nbr]); mean = X_t.mean(0)
    xc = np.array(next(n[2] for n in DB_nodes if n[0] == "c1")); a = xc @ SELF_C; b = mean @ REL_TC; pre = a + b; out = np.maximum(pre, 0)
    s = dm(r"\mathbf{x}_{c_1}=" + rv(xc) + r"\quad \mathbf{x}_{t_1}=" + rv(X_t[0]) + r",\ \mathbf{x}_{t_2}=" + rv(X_t[1]) + r",\ \mathbf{x}_{t_4}=" + rv(X_t[2]))
    s += dm(r"\text{mean}_{\text{tx}\to\text{cust}}=\tfrac13\left(" + "+".join(rv(x) for x in X_t) + r"\right)=" + rv(mean))
    s += dm(r"\mathbf{x}_{c_1}W_{\text{self}}=" + rv(xc) + bm(SELF_C) + "=" + rv(a))
    s += dm(r"\text{mean}\cdot W_{\text{tx}\to\text{cust}}=" + rv(mean) + bm(REL_TC) + "=" + rv(b))
    s += dm(r"\mathbf{h}'_{c_1}=\mathrm{ReLU}(" + rv(a) + "+" + rv(b) + ")=\\mathrm{ReLU}(" + rv(pre) + ")=" + rv(out))
    leak = np.array([next(n[2] for n in DB_nodes if n[0] == t) for t in ("t1", "t2", "t4", "t6")]).mean(0); lo = np.maximum(xc @ SELF_C + leak @ REL_TC, 0)
    return s, out, lo

# ---------------- RelGT walk-through ----------------
RES = c.res; PAR = c.PAR; toks = RES["toks"]
def relgt_param_tables():
    def m(name, M): return f"<tr><td class='l'>{name}</td><td>{im(bm(M))}</td></tr>"
    rows = [m(r"W_{\text{feat}}^{\text{customer}}", PAR["Wf"]["customer"]), m(r"W_{\text{feat}}^{\text{product}}", PAR["Wf"]["product"]), m(r"W_{\text{feat}}^{\text{transaction}}", PAR["Wf"]["transaction"]),
            m(r"W_{\text{type}}\ (d\times|\mathcal{T}|)", PAR["Wtype"]), m(r"W_{\text{hop}}\ (d\times h_{\max})", PAR["Whop"]), m(r"W_{\text{time}}\ (d\times1)", PAR["Wtime"]), m(r"W_{\text{pe}}", PAR["Wpe"]),
            m(r"O\ (5d\times d)", PAR["O"]), m(r"W_Q", PAR["Wq"]), m(r"W_K", PAR["Wk"]), m(r"W_V", PAR["Wv"]), m(r"\text{pool logits (first 7 used in steps 4-6; the 8th only in step 7)}", PAR["pool_logits"][:8]),
            m(r"C\ (B\times d)\ \text{centroids}", PAR["C"]), m(r"W_Q^{g}", PAR["Wqg"]), m(r"W_K^{g}", PAR["Wkg"]), m(r"W_V^{g}", PAR["Wvg"]), m(r"W_{\text{out}}\ (2d\times d)", PAR["W1"]), m(r"b_{\text{out}}", PAR["b1"]), m(r"w_{\text{head}}", PAR["wh"]), m(r"b_{\text{head}}", PAR["bh"])]
    z = "".join(f"<tr><td class='l'>{chip(k)}{' (only used in step 7)' if k == 't6' else ''}</td><td>{vl(PAR['Zrand'][k])}</td></tr>" for k in list(toks) + ["t6"])
    return '<div class="tw"><table class="t"><tbody>' + "".join(rows) + "</tbody></table></div>", f'<div class="tw"><table class="t"><thead><tr><th>node</th><th>Z<sub>random</sub> row</th></tr></thead><tbody>{z}</tbody></table></div>'
def relgt_sample_table():
    rows = []
    for k in toks:
        nd = next(x for x in DB_nodes if x[0] == k); rows.append([chip(k), nd[1], vl(nd[2]), nd[3], RES["hop"][k], f"{nd[3]} − {c.TSEED} = {nd[3] - c.TSEED}", f((nd[3] - c.TSEED) / c.TSCALE)])
    return table(["token", "table", "raw features x", "timestamp τ", "hop p", "Δτ in days", "Δτ/30"], rows)
def relgt_elements_table():
    rows = []
    for i, k in enumerate(toks):
        e = RES["el"][k]; rows.append([chip(k), vl(e["feat"]), vl(e["type"]), vl(e["hop"]), vl(e["time"]), vl(e["pe"])])
    return table(["token", "h<sub>feat</sub> = xW<sub>feat</sub>", "h<sub>type</sub>", "h<sub>hop</sub>", "h<sub>time</sub>", "h<sub>pe</sub>"], rows)
def relgt_token_table():
    rows = [[chip(k), vl(RES["Hcat"][i], 3), vl(RES["Tok"][i])] for i, k in enumerate(toks)]
    return table(["token", "concatenation (10 numbers)", "h<sub>token</sub> = concat · O"], rows)
def relgt_qkv_table():
    rows = [[chip(k), vl(RES["Q"][i]), vl(RES["K"][i]), vl(RES["V"][i])] for i, k in enumerate(toks)]
    return table(["token", "q = hW<sub>Q</sub>", "k = hW<sub>K</sub>", "v = hW<sub>V</sub>"], rows)
def relgt_seed_row():
    rows = [[chip(k), f(RES["S"][0][j]), f(math.exp(RES["S"][0][j])), f(RES["A"][0][j]), vl(RES["V"][j]), vl(RES["A"][0][j] * RES["V"][j])] for j, k in enumerate(toks)]
    return table(["key token", "score q·k/√d", "exp(score)", "α (softmax)", "v", "α·v"], rows)
def relgt_attn_heat():
    n = len(toks); head = "".join(f"<th>{k}</th>" for k in toks); body = ""
    for i in range(n):
        body += f"<tr><th>{toks[i]}</th>" + "".join(f'<td style="background:rgba(79,70,229,{min(0.9, RES["A"][i][j] * 1.4):.2f});color:{"#fff" if RES["A"][i][j] > 0.35 else "inherit"}">{f(RES["A"][i][j], 2)}</td>' for j in range(n)) + "</tr>"
    return f'<div class="tw"><table class="t heat"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div>'
def relgt_pool_table():
    rows = [[chip(k), f(RES["pool"][i]), vl(RES["Hl"][i]), vl(RES["pool"][i] * RES["Hl"][i])] for i, k in enumerate(toks)]
    return table(["token", "pool weight π", "H<sup>loc</sup> = h + Σαv", "π · H<sup>loc</sup>"], rows)
def relgt_global_table():
    rows = [[f"c<sub>{b+1}</sub>", vl(PAR["C"][b]), vl(RES["Kg"][b]), vl(RES["Vg"][b]), f(RES["sg"][b]), f(RES["ag"][b])] for b in range(2)]
    return table(["centroid", "c", "k = cW<sub>K</sub><sup>g</sup>", "v = cW<sub>V</sub><sup>g</sup>", "score q·k/√d", "α"], rows)
def ema_tables():
    E = c.R["ema"]
    t1 = table(["seed feature", "distance to c₁=" + vl(E["cent"][0]), "distance to c₂=" + vl(E["cent"][1]), "assigned"], [[vl(E["batch"][i]), f(E["dist"][i][0]), f(E["dist"][i][1]), f"c{E['asg'][i]+1}"] for i in range(4)])
    t2 = []
    for b in range(2):
        m = E["batch"][E["asg"] == b].mean(0); t2.append(f"c<sub>{b+1}</sub>: mean of assigned = {vl(m)};  new = {f(E['decay'])}·{vl(E['cent'][b])} + {f(1-E['decay'])}·{vl(m)} = <b>{vl(E['new'][b])}</b>")
    return t1, "<br>".join(t2)

# ---------------- diagrams drawn from the data ----------------
_POS = {"c1": (80, 120), "c2": (80, 235), "c3": (80, 330), "t1": (310, 40), "t2": (310, 100), "t4": (310, 160), "t6": (310, 220), "t3": (310, 280), "t5": (310, 340),
        "p1": (540, 110), "p2": (540, 215), "p3": (540, 320)}
_COL = {"customer": "var(--c-cust)", "product": "var(--c-prod)", "transaction": "var(--c-tx)"}
def db_svg(T=None, seed=None):
    out = ['<svg viewBox="0 0 640 390" width="640" role="img" aria-label="relational entity graph">']
    vis = lambda n: T is None or next(x[3] for x in DB_nodes if x[0] == n) <= T
    for u, v in c.DB_edges:
        on = vis(u) and vis(v); (x1, y1), (x2, y2) = _POS[u], _POS[v]
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--mute)" stroke-width="{2.2 if on else 1.2}" stroke-dasharray="{"" if on else "5 5"}" opacity="{1 if on else .35}"/>')
    for n in DB_nodes:
        k = n[0]; x, y = _POS[k]; on = vis(k); fill = _COL[n[1]]
        out.append(f'<g opacity="{1 if on else .3}"><circle cx="{x}" cy="{y}" r="{23 if k != seed else 27}" fill="{fill}" stroke="{"var(--ink)" if k == seed else "var(--bg)"}" stroke-width="{4 if k == seed else 2}"/>'
                   f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="15" font-weight="700" fill="#fff">{k}</text><text x="{x}" y="{y+(41 if n[1] != "product" else 41)}" text-anchor="middle" font-size="11.5" fill="var(--mute)">{"day " + str(n[3]) if n[1] == "transaction" else ("signup " + str(n[3]) if n[1] == "customer" else "")}</text></g>')
    for label, x in (("customers", 80), ("transactions", 310), ("products", 540)):
        out.append(f'<text x="{x}" y="14" text-anchor="middle" font-size="13" font-weight="700" fill="var(--mute)">{label}</text>')
    out.append("</svg>"); return "".join(out)
def timeline_svg():
    x0, x1 = 50, 600; X = lambda d: x0 + (x1 - x0) * d / 70; o = ['<svg viewBox="0 0 640 170" width="640" role="img" aria-label="timeline of customer c1">']
    o.append(f'<line x1="{x0}" y1="95" x2="{x1}" y2="95" stroke="var(--mute)" stroke-width="2"/>')
    for d in range(0, 71, 10): o.append(f'<line x1="{X(d)}" y1="90" x2="{X(d)}" y2="100" stroke="var(--mute)"/><text x="{X(d)}" y="117" text-anchor="middle" font-size="12" fill="var(--mute)">{d}</text>')
    o.append(f'<rect x="{X(c.TSEED)}" y="30" width="{X(70)-X(c.TSEED)}" height="130" fill="var(--bad)" opacity=".08"/><line x1="{X(c.TSEED)}" y1="24" x2="{X(c.TSEED)}" y2="150" stroke="var(--bad)" stroke-width="3"/>')
    o.append(f'<text x="{X(c.TSEED)-6}" y="22" text-anchor="end" font-size="13" font-weight="700" fill="var(--ink)">seed time T = {c.TSEED}: the model may only look left of this line</text>')
    for t in ("t1", "t2", "t4", "t6"):
        n = next(x for x in DB_nodes if x[0] == t); fut = n[3] > c.TSEED
        o.append(f'<circle cx="{X(n[3])}" cy="95" r="12" fill="var(--c-tx)" opacity="{.45 if fut else 1}"/><text x="{X(n[3])}" y="99" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">{t}</text><text x="{X(n[3])}" y="{70}" text-anchor="middle" font-size="12" fill="var(--ink)">{f(n[2][0]*100,0)}</text>')
    o.append(f'<text x="{X(55)}" y="150" text-anchor="middle" font-size="12.5" fill="var(--bad)" font-weight="700">future: contains the label, must stay hidden</text>')
    o.append('<text x="50" y="52" font-size="12" fill="var(--mute)">numbers above dots = transaction amount</text></svg>'); return "".join(o)

# ---------------- RelGT hand-trace helpers ----------------
def _node(k): return next(x for x in DB_nodes if x[0] == k)
def relgt_token_trace(k):
    n = _node(k); ty = ntype.index(n[1]); x = np.array(n[2]); W = PAR["Wf"][n[1]]; hp = RES["hop"][k]; dtau = n[3] - c.TSEED; e = RES["el"][k]; i = toks.index(k)
    s = dm(r"\text{Token } " + k + r"\ (\text{" + n[1] + r"},\ \tau=" + str(n[3]) + r",\ \text{hop }" + str(hp) + r")")
    s += dm(r"\mathbf{h}_{\text{feat}}=\mathbf{x}W_{\text{feat}}^{\text{" + n[1] + r"}}=" + rv(x) + bm(W) + "=" + rv(e["feat"]))
    s += dm(r"\mathbf{h}_{\text{type}}=W_{\text{type}}\,\mathrm{onehot}(\text{" + n[1] + r"})=\text{column " + str(ty + 1) + r" of }W_{\text{type}}=" + rv(e["type"]))
    s += dm(r"\mathbf{h}_{\text{hop}}=W_{\text{hop}}\,\mathrm{onehot}(" + str(hp) + r")=\text{column " + str(hp + 1) + r" of }W_{\text{hop}}=" + rv(e["hop"]))
    s += dm(r"\mathbf{h}_{\text{time}}=W_{\text{time}}\cdot\frac{\tau(" + k + r")-\tau(c_1)}{30}=" + rv(PAR["Wtime"][:, 0]) + r"\cdot\frac{" + str(dtau) + r"}{30}=" + rv(PAR["Wtime"][:, 0]) + r"\cdot" + f(dtau / c.TSCALE) + "=" + rv(e["time"]))
    return s
def pe_trace(k):
    i = toks.index(k); Zl = RES["Zl"]; Aln = RES["Aln"]; agg = Aln[i] @ Zl; out = np.maximum(agg @ PAR["Wpe"], 0)
    nb = [toks[j] for j in range(len(toks)) if RES["Al"][i][j] == 1]
    terms = " + ".join(f"{f(Aln[i][j])}\\cdot" + rv(Zl[j], 1) for j in [i] + [toks.index(b) for b in nb])
    return dm(r"\text{neighbours of } " + k + r" \text{ in the sampled subgraph: } " + ", ".join(nb) + r"\ (\text{plus itself})") + dm(r"(\hat{A}_{\text{norm}}Z)_{" + k + "}=" + terms + "=" + rv(agg)) + dm(r"\mathbf{h}_{\text{pe}}(" + k + r")=\mathrm{ReLU}\big(" + rv(agg) + bm(PAR["Wpe"]) + r"\big)=" + rv(out))
def pe_symmetry():
    ones = {k: np.array([1.0, 1.0]) for k in PAR["Zrand"]}; r1 = c.relgt_forward(c.SEED, c.TSEED, None, PAR, ones)
    rows = [[chip(k), vl(r1["PE"][toks.index(k)]), vl(PAR["Zrand"][k]), vl(RES["PE"][toks.index(k)])] for k in ("t1", "t2", "t4")]
    return table(["token", "h<sub>pe</sub> if every Z = [1, 1]", "its random Z", "h<sub>pe</sub> with the random Z"], rows)
