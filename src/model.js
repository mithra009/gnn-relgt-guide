/* Pure maths shared by the widgets (no DOM). Tested in node against the Python reference. */
const relu = x => Math.max(0, x);
const mmul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const vm = (v, M) => M[0].map((_, j) => v.reduce((s, x, k) => s + x * M[k][j], 0));
const softmaxRow = r => { const m = Math.max(...r), e = r.map(x => Math.exp(x - m)), z = e.reduce((a, b) => a + b, 0); return e.map(x => x / z); };
const colOf = (M, j) => M.map(r => r[j]);

function dbIndex(DATA) {
  const nodes = DATA.DB_nodes.map(n => ({ id: n[0], type: n[1], x: n[2], tau: n[3] })), byId = {}; nodes.forEach((n, i) => { n.i = i; byId[n.id] = n; });
  return { nodes, byId };
}
/* time-aware 2-hop sample: only nodes with timestamp <= T; BFS over undirected FK edges; order by (hop, node order) */
function sampleNodes(DATA, seed, T, K, hMax = 2) {
  const { nodes, byId } = dbIndex(DATA), ok = new Set(nodes.filter(n => n.tau <= T).map(n => n.id)), adj = {};
  nodes.forEach(n => adj[n.id] = []);
  DATA.DB_edges.forEach(([u, v]) => { if (ok.has(u) && ok.has(v)) { adj[u].push(v); adj[v].push(u); } });
  const hop = { [seed]: 0 }; let fr = [seed];
  for (let h = 1; h <= hMax; h++) { const nx = []; fr.forEach(u => adj[u].forEach(v => { if (!(v in hop)) { hop[v] = h; nx.push(v); } })); fr = nx; }
  let order = Object.keys(hop).filter(k => k !== seed).sort((a, b) => hop[a] - hop[b] || byId[a].i - byId[b].i);
  const eligibleCount = order.length; if (K != null) order = order.slice(0, K);
  return { toks: [seed, ...order], hop, eligibleCount };
}
function relgtForward(DATA, seed, T, K, Zr) {
  const P = DATA.PAR, d = 2, { byId } = dbIndex(DATA), { toks, hop, eligibleCount } = sampleNodes(DATA, seed, T, K), n = toks.length, ntype = DATA.ntype;
  Zr = Zr || P.Zrand; const pos = {}; toks.forEach((k, i) => pos[k] = i);
  const Al = Array.from({ length: n }, () => new Array(n).fill(0));
  DATA.DB_edges.forEach(([u, v]) => { if (u in pos && v in pos) { Al[pos[u]][pos[v]] = 1; Al[pos[v]][pos[u]] = 1; } });
  const Alh = Al.map((r, i) => r.map((v, j) => v + (i === j ? 1 : 0))), dd = Alh.map(r => r.reduce((a, b) => a + b, 0));
  const Aln = Alh.map((r, i) => r.map((v, j) => v / Math.sqrt(dd[i] * dd[j])));
  const PE = mmul(mmul(Aln, toks.map(k => Zr[k])), P.Wpe).map(r => r.map(relu));
  const parts = toks.map((k, i) => {
    const nd = byId[k], ty = ntype.indexOf(nd.type);
    return [].concat(vm(nd.x, P.Wf[nd.type]), colOf(P.Wtype, ty), colOf(P.Whop, hop[k]), colOf(P.Wtime, 0).map(w => w * ((nd.tau - T) / DATA.TSCALE)), PE[i]);
  });
  const Tok = mmul(parts, P.O), Q = mmul(Tok, P.Wq), Kk = mmul(Tok, P.Wk), V = mmul(Tok, P.Wv);
  const S = Q.map(q => Kk.map(k => (q[0] * k[0] + q[1] * k[1]) / Math.sqrt(d))), A = S.map(softmaxRow);
  const Hl = Tok.map((t, i) => t.map((v, c) => v + A[i].reduce((s, a, j) => s + a * V[j][c], 0)));
  const pl = softmaxRow(P.pool_logits.slice(0, n)), hloc = [0, 1].map(c => pl.reduce((s, p, i) => s + p * Hl[i][c], 0));
  const qg = vm(hloc, P.Wqg), Kg = mmul(P.C, P.Wkg), Vg = mmul(P.C, P.Wvg), ag = softmaxRow(Kg.map(k => (qg[0] * k[0] + qg[1] * k[1]) / Math.sqrt(d)));
  const hglob = [0, 1].map(c => ag.reduce((s, a, b) => s + a * Vg[b][c], 0)), cat = hloc.concat(hglob);
  const hout = vm(cat, P.W1).map((v, j) => relu(v + P.b1[j])), logit = hout[0] * P.wh[0][0] + hout[1] * P.wh[1][0] + P.bh[0];
  return { toks, hop, eligibleCount, Tok, A, pool: pl, hloc, ag, hglob, hout, logit, p: 1 / (1 + Math.exp(-logit)), parts, PE };
}
/* Weisfeiler-Leman colour refinement; returns list of colour arrays per round and whether the multisets differ */
function wlRounds(adj, rounds) {
  let col = adj.map(() => "c"); const hist = [col.slice()];
  for (let r = 0; r < rounds; r++) {
    const sig = adj.map((nb, i) => col[i] + "|" + nb.map(j => col[j]).sort().join(","));
    const names = {}; let c = 0; [...new Set(sig)].sort().forEach(s => names[s] = "c" + (++c)); col = sig.map(s => names[s]); hist.push(col.slice());
  }
  return hist;
}
if (typeof module !== "undefined") module.exports = { relgtForward, sampleNodes, wlRounds, mmul, softmaxRow };
