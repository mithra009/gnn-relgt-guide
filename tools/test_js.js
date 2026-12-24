const M = require("../src/model.js"), D = require("../src/data.json"), E = require("./expected_relgt.json"); let n = 0, worst = 0;
for (const c of E) {
  const r = M.relgtForward(D, c.seed, c.T, c.K);
  if (JSON.stringify(r.toks) !== JSON.stringify(c.toks)) throw new Error("tokens differ " + c.seed + " " + c.T);
  const diffs = [Math.abs(r.logit - c.logit), Math.abs(r.p - c.p), ...r.hloc.map((v, i) => Math.abs(v - c.hloc[i])), ...r.hglob.map((v, i) => Math.abs(v - c.hglob[i]))];
  r.A.forEach((row, i) => row.forEach((v, j) => diffs.push(Math.abs(v - c.A[i][j])))); r.Tok.forEach((row, i) => row.forEach((v, j) => diffs.push(Math.abs(v - c.tok[i][j]))));
  worst = Math.max(worst, ...diffs); n++;
}
if (worst > 1e-9) throw new Error("max diff " + worst);
// WL: 6-cycle vs two triangles are indistinguishable; path vs star are not
const cyc6 = [...Array(6)].map((_, i) => [(i + 1) % 6, (i + 5) % 6]), tri2 = [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]];
const h1 = M.wlRounds(cyc6, 3), h2 = M.wlRounds(tri2, 3), same = JSON.stringify(h1[3].map(c => c)) === JSON.stringify(h2[3].map(c => c));
const path4 = [[1], [0, 2], [1, 3], [2]], star4 = [[1, 2, 3], [0], [0], [0]]; const p = M.wlRounds(path4, 2)[2], s = M.wlRounds(star4, 2)[2];
if (!same || new Set(p).size === new Set(s).size && JSON.stringify([...p].sort()) === JSON.stringify([...s].sort())) throw new Error("WL expectations");
console.log("JS port matches Python on " + n + " cases (max abs diff " + worst.toExponential(2) + "); WL: C6 == 2xC3 indistinguishable, path4 != star4");
