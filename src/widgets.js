/* interactive widgets. needs model.js (relgtForward, sampleNodes, wlRounds, mmul, softmaxRow) and DATA */
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
function h(tag, attrs, ...kids) { const e = document.createElement(tag); for (const k in (attrs || {})) { const v = attrs[k]; if (v == null || v === false) continue; if (k === "html") e.innerHTML = v; else if (k.startsWith("on")) e[k] = v; else e.setAttribute(k, v === true ? "" : v); } kids.flat(9).forEach(c => { if (c == null || c === false) return; e.append(c.nodeType ? c : document.createTextNode(String(c))); }); return e; }
const SVGNS = "http://www.w3.org/2000/svg";
function sv(tag, attrs, ...kids) { const e = document.createElementNS(SVGNS, tag); for (const k in (attrs || {})) { const v = attrs[k]; if (v == null) continue; if (k === "text") e.textContent = v; else if (k.startsWith("on")) e[k] = v; else e.setAttribute(k, v); } kids.flat(9).forEach(c => c && e.append(c)); return e; }
const f4 = x => (Math.round(x * 10000) / 10000).toString().replace(/^-0$/, "0");
const vecs = v => "[" + v.map(f4).join(", ") + "]";
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const typeClass = t => t === "customer" ? "cust" : t === "product" ? "prod" : "tx";
function table(head, rows, cls) { return h("div", { class: "tw" }, h("table", { class: "t " + (cls || "") }, h("thead", {}, h("tr", {}, head.map(x => h("th", {}, x)))), h("tbody", {}, rows.map(r => h("tr", {}, r.map(c => h("td", {}, c))))))); }

/* ---------- 1. message-passing explorer ---------- */
function initMP(root) {
  const { names, A, X, W1, P, dt } = DATA, pos = [[90, 60], [90, 200], [250, 130], [410, 130], [540, 130]], st = { sel: 2, agg: "sum", w: true };
  const svg = sv("svg", { viewBox: "0 0 640 270", width: "100%" }), out = h("div", { class: "out" });
  const nb = i => A[i].map((v, j) => v ? j : -1).filter(j => j >= 0);
  function draw() {
    svg.replaceChildren();
    DATA.edges.forEach(([u, v]) => { const a = names.indexOf(u), b = names.indexOf(v), on = (a === st.sel && nb(st.sel).includes(b)) || (b === st.sel && nb(st.sel).includes(a)); svg.append(sv("line", { x1: pos[a][0], y1: pos[a][1], x2: pos[b][0], y2: pos[b][1], stroke: on ? css("--acc") : css("--line"), "stroke-width": on ? 5 : 3 })); });
    names.forEach((n, i) => { const isSel = i === st.sel, isNb = nb(st.sel).includes(i); const g = sv("g", { style: "cursor:pointer", onclick: () => { st.sel = i; draw(); } }, sv("circle", { cx: pos[i][0], cy: pos[i][1], r: 30, fill: isSel ? css("--acc") : isNb ? css("--panel2") : css("--panel"), stroke: isNb || isSel ? css("--acc") : css("--line"), "stroke-width": 3 }), sv("text", { x: pos[i][0], y: pos[i][1] + 5, "text-anchor": "middle", "font-size": 18, "font-weight": 700, fill: isSel ? "#fff" : css("--ink"), text: n }), sv("text", { x: pos[i][0], y: pos[i][1] + 52, "text-anchor": "middle", "font-size": 13, fill: css("--mute"), text: "x=" + vecs(X[i]) })); svg.append(g); });
    const v = st.sel, nbrs = nb(v), rows = [], agg = [0, 0];
    const members = [v, ...nbrs];
    members.forEach(j => { const w = st.agg === "sum" ? 1 : st.agg === "mean" ? 1 / dt[v] : 1 / Math.sqrt(dt[v] * dt[j]); rows.push([names[j] + (j === v ? " (self)" : ""), vecs(X[j]), f4(w), vecs(X[j].map(x => x * w))]); agg[0] += X[j][0] * w; agg[1] += X[j][1] * w; });
    const z = [agg[0] * W1[0][0] + agg[1] * W1[1][0], agg[0] * W1[0][1] + agg[1] * W1[1][1]], hh = z.map(t => Math.max(0, t));
    out.replaceChildren(table(["from", "feature x", "weight", "weight · x"], rows), h("p", {}, "Aggregated: " + vecs(agg)), st.w ? h("p", {}, "× W₁ = " + vecs(z) + "   →  ReLU = ", h("b", {}, vecs(hh))) : null);
  }
  root.append(h("div", { class: "ctrls" }, h("label", {}, "Aggregator", h("select", { onchange: e => { st.agg = e.target.value; draw(); } }, h("option", { value: "sum" }, "sum (with self)"), h("option", { value: "mean" }, "mean (with self)"), h("option", { value: "gcn" }, "GCN: 1/√(d̃ᵢd̃ⱼ)"))), h("label", {}, "Apply W₁ and ReLU", h("select", { onchange: e => { st.w = e.target.value === "1"; draw(); } }, h("option", { value: "1" }, "yes"), h("option", { value: "0" }, "no")))), svg, out); draw();
}

/* ---------- 2. Weisfeiler-Leman stepper ---------- */
function initWL(root) {
  const pairs = {
    "6-cycle  vs  two triangles": [[...Array(6)].map((_, i) => [(i + 1) % 6, (i + 5) % 6]), [[1, 2], [0, 2], [0, 1], [4, 5], [3, 5], [3, 4]], [[0, -1], [1, -1], [1, 0], [0, 1], [-1, 0], [-1, -1]].length ? null : null],
    "path of 4  vs  star of 4": [[[1], [0, 2], [1, 3], [2]], [[1, 2, 3], [0], [0], [0]]]
  };
  const st = { pair: Object.keys(pairs)[0], r: 0 }, out = h("div", { class: "out" });
  const lay = { "6-cycle  vs  two triangles": [[[60, 20], [110, 45], [110, 95], [60, 120], [10, 95], [10, 45]], [[30, 30], [100, 30], [65, 110], [30, 30 + 0], [0, 0], [0, 0]]] };
  const palette = ["#4f46e5", "#16a34a", "#d97706", "#dc2626", "#0ea5e9", "#a855f7"]; const colName = {};
  function coords(i, n, which, key) { if (key.startsWith("path")) { return which === 0 ? [20 + i * 45, 70] : (i === 0 ? [90, 70] : [90 + 55 * Math.cos(-1 + (i - 1) * 1.0), 70 + 55 * Math.sin(-1 + (i - 1) * 1.0)]); } if (which === 0) { const a = i / 6 * 2 * Math.PI; return [75 + 55 * Math.cos(a), 75 + 55 * Math.sin(a)]; } const t = i < 3 ? 0 : 1, k = i % 3, a = k / 3 * 2 * Math.PI; return [t ? 120 + 40 * Math.cos(a) : 40 + 40 * Math.cos(a), 75 + 40 * Math.sin(a)]; }
  function render() {
    const [g1, g2] = pairs[st.pair], rounds = 3, H1 = wlRounds(g1, rounds), H2 = wlRounds(g2, rounds), r = st.r, names = {}; let c = 0;
    [...H1[r], ...H2[r]].forEach(x => { if (!(x in names)) names[x] = palette[(c++) % 6]; });
    const draw = (g, hist, which) => { const s = sv("svg", { viewBox: "0 0 200 150", width: 200 }); g.forEach((nb, i) => nb.forEach(j => { if (j > i) { const a = coords(i, g.length, which, st.pair), b = coords(j, g.length, which, st.pair); s.append(sv("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: css("--mute"), "stroke-width": 2 })); } })); g.forEach((_, i) => { const p = coords(i, g.length, which, st.pair); s.append(sv("circle", { cx: p[0], cy: p[1], r: 11, fill: names[hist[r][i]], stroke: css("--bg"), "stroke-width": 2 }), sv("text", { x: p[0], y: p[1] + 4, "text-anchor": "middle", "font-size": 11, fill: "#fff", "font-weight": 700, text: hist[r][i].replace("c", "") })); }); return s; };
    const ms = hist => JSON.stringify([...hist[r]].sort()), same = ms(H1) === ms(H2);
    out.replaceChildren(h("div", { style: "display:flex;gap:18px;flex-wrap:wrap;align-items:center" }, draw(g1, H1, 0), draw(g2, H2, 1)), h("p", {}, r === 0 ? "Round 0: every node starts with the same colour." : "Round " + r + ": each node's new colour = (its old colour, the multiset of its neighbours' old colours)."), h("p", {}, "Colour histograms are ", h("b", {}, same ? "IDENTICAL" : "DIFFERENT"), same ? " in this round, so 1-WL (and any message-passing GNN) cannot tell the graphs apart yet." : " in this round: the graphs are now distinguished."));
  }
  root.append(h("div", { class: "ctrls" }, h("label", {}, "Pair of graphs", h("select", { onchange: e => { st.pair = e.target.value; st.r = 0; render(); } }, Object.keys(pairs).map(k => h("option", { value: k }, k)))), h("button", { class: "btn", onclick: () => { st.r = Math.min(3, st.r + 1); render(); } }, "Next round"), h("button", { class: "btn g", onclick: () => { st.r = 0; render(); } }, "Reset")), out); render();
}

/* ---------- 3. over-smoothing ---------- */
function initSmooth(root) {
  const { P, dt, X } = DATA, out = h("div", { class: "out" }), inp = h("input", { type: "range", min: 0, max: 50, value: 0 }), lab = h("b", {}, "0");
  function run(k) { let x = X.map(r => r[0]); for (let s = 0; s < k; s++) x = P.map(row => row.reduce((a, p, j) => a + p * x[j], 0)); return x; }
  function draw() {
    const k = +inp.value; lab.textContent = k; const x = run(k), r = x.map((v, i) => v / Math.sqrt(dt[i])), spread = Math.max(...r) - Math.min(...r), svg = sv("svg", { viewBox: "0 0 560 170", width: "100%" }), mx = Math.max(1.3, ...r);
    r.forEach((v, i) => { const hh = v / mx * 110; svg.append(sv("rect", { x: 40 + i * 100, y: 140 - hh, width: 60, height: hh, fill: css("--acc"), rx: 6 }), sv("text", { x: 70 + i * 100, y: 158, "text-anchor": "middle", "font-size": 13, fill: css("--mute"), text: DATA.names[i] }), sv("text", { x: 70 + i * 100, y: 134 - hh, "text-anchor": "middle", "font-size": 12, fill: css("--ink"), text: f4(v) })); });
    out.replaceChildren(svg, h("p", {}, "After ", h("b", {}, k), " propagation steps, the degree-corrected feature xᵢ/√d̃ᵢ of the 5 nodes spans ", h("b", {}, spread.toFixed(5)), ". It converges to the single number ", h("b", {}, DATA.limit.toFixed(5)), " for every node: the nodes become indistinguishable."));
  }
  inp.oninput = draw; root.append(h("div", { class: "ctrls" }, h("label", {}, "Number of propagation steps k: ", lab, inp)), out); draw();
}

/* ---------- 4. RelGT explorer ---------- */
function initRelGT(root) {
  const { byId } = dbIndex(DATA), st = { seed: "c1", T: 40, K: 8, Z: null }, out = h("div", { class: "out" }), kLab = h("b", {}, ""), tLab = h("b", {}, "");
  const rnd = (() => { let s = 12345; return () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296; })();
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  function draw() {
    const { toks, hop, eligibleCount } = sampleNodes(DATA, st.seed, st.T, null), Kmax = Math.max(1, eligibleCount); if (st.K > Kmax) st.K = Kmax; kRange.max = Kmax; kRange.value = st.K; kLab.textContent = st.K + " (of " + eligibleCount + " eligible)"; tLab.textContent = st.T;
    const r = relgtForward(DATA, st.seed, st.T, st.K, st.Z), sd = byId[st.seed];
    const rows = DATA.DB_nodes.map(n => { const elig = n[3] <= st.T, used = r.toks.includes(n[0]); return [h("span", { class: "chip " + typeClass(n[1]) }, n[0]), n[3], elig ? "yes" : h("span", { class: "chip bad" }, "future: hidden"), used ? hop[n[0]] : (elig && hop[n[0]] != null ? "reachable, not in top-K" : "–"), used ? "✓ token" : ""]; });
    const hm = h("table", { class: "t heat" }, h("thead", {}, h("tr", {}, h("th", {}), r.toks.map(k => h("th", {}, k)))), h("tbody", {}, r.A.map((row, i) => h("tr", {}, h("th", {}, r.toks[i]), row.map(v => h("td", { style: "background:rgba(79,70,229," + Math.min(0.9, v * 1.4).toFixed(2) + ");color:" + (v > 0.35 ? "#fff" : "inherit") }, v.toFixed(2)))))));
    out.replaceChildren(h("p", {}, "Seed ", h("span", { class: "chip cust" }, st.seed), " at prediction time ", h("b", {}, "day " + st.T), ". Only rows with timestamp ≤ " + st.T + " may be used."), table(["row", "timestamp (day)", "visible at T?", "hop from seed", "role"], rows),
      h("h4", {}, "Local all-pair attention among the " + r.toks.length + " tokens (row = query token, each row sums to 1)"), hm,
      h("p", {}, "Local representation  h_local = ", h("b", {}, vecs(r.hloc)), ";  attention to the B = 2 global centroids = ", h("b", {}, vecs(r.ag)), ";  prediction  p(y=1) = ", h("b", {}, r.p.toFixed(4))),
      h("p", { class: "small" }, "The weights are the fixed illustrative parameters of the hand-computed example in section 19, not a trained model, so p is not a meaningful forecast. The point is the data flow: change T and watch rows disappear."));
  }
  const kRange = h("input", { type: "range", min: 1, max: 8, value: 8, oninput: e => { st.K = +e.target.value; draw(); } });
  root.append(h("div", { class: "ctrls" },
    h("label", {}, "Seed customer", h("select", { onchange: e => { st.seed = e.target.value; draw(); } }, ["c1", "c2", "c3"].map(c => h("option", { value: c }, c)))),
    h("label", {}, "Prediction time T (day): ", tLab, h("input", { type: "range", min: 0, max: 70, value: 40, oninput: e => { st.T = +e.target.value; draw(); } })),
    h("label", {}, "Local context size K: ", kLab, kRange),
    h("label", {}, "Random PE features", h("div", {}, h("button", { class: "btn g", onclick: () => { st.Z = {}; DATA.DB_nodes.forEach(n => st.Z[n[0]] = [Math.round(gauss() * 10) / 10, Math.round(gauss() * 10) / 10]); draw(); } }, "Resample"), " ", h("button", { class: "btn g", onclick: () => { st.Z = null; draw(); } }, "Reset")))), out); draw();
}

/* ---------- 5. quiz ---------- */
function initQuiz(root, Q) {
  let score = 0, done = 0; const tally = h("p", { class: "small" }, "Score: 0 / " + Q.length);
  Q.forEach((q, qi) => { const box = h("div", { class: "q" }, h("b", {}, (qi + 1) + ". " + q.q), h("div", { class: "opts" }, q.o.map((o, oi) => h("button", { onclick: e => { if (box.classList.contains("done")) return; box.classList.add("done"); done++; const ok = oi === q.a; if (ok) score++; e.target.classList.add(ok ? "right" : "wrong"); $$(".opts button", box)[q.a].classList.add("right"); tally.textContent = "Score: " + score + " / " + Q.length + (done === Q.length ? "  (finished)" : ""); } }, o))), h("div", { class: "why" }, q.w)); root.append(box); });
  root.prepend(tally);
}

/* ---------- page chrome ---------- */
/* ---------- chapters: hash router, header label, progress ---------- */
const CHTITLES = {};
function visited() { try { return JSON.parse(localStorage.getItem("gnn_visited") || "[]"); } catch (e) { return []; } }
function markVisited(n) { if (!n) return; const v = visited(); if (!v.includes(n)) { v.push(n); try { localStorage.setItem("gnn_visited", JSON.stringify(v)); } catch (e) {} } paintVisited(); }
function paintVisited() { const v = visited(); $$(".chrow").forEach(r => r.classList.toggle("done", v.includes(+r.dataset.ch))); }
function activeView() { return $(".view:not([hidden])"); }
function route() {
  const h = location.hash || "#/home", m = h.match(/^#\/ch\/(\d+)$/); let chn = 0, target = null;
  if (m && +m[1] >= 1 && +m[1] <= NCH) chn = +m[1];
  else if (h !== "#/home" && h !== "#" && h.length > 1) { const id = decodeURIComponent(h.slice(1)); if (id in SECCH) { chn = SECCH[id]; target = id; } }
  $$(".view").forEach(v => v.hidden = v.id !== (chn ? "ch" + chn : "home"));
  if (target && target !== "top") { const el = document.getElementById(target); requestAnimationFrame(() => { document.documentElement.style.scrollBehavior = "auto"; el && el.scrollIntoView(); document.documentElement.style.scrollBehavior = ""; }); } else window.scrollTo(0, 0);
  const t = $("#toc"); t && t.classList.remove("open"); spy();
}
function spy() {
  const v = activeView(), bar = $("#prog"), cur = $("#cur"), t = document.documentElement; if (!v) return;
  bar.style.width = (t.scrollHeight > t.clientHeight ? t.scrollTop / (t.scrollHeight - t.clientHeight) * 100 : 0) + "%";
  const secs = $$("section", v); let c = 0; secs.forEach((s, i) => { if (s.getBoundingClientRect().top < 140) c = i; });
  $$("#toc a").forEach(a => a.classList.remove("on")); const sid = secs[c] && secs[c].id; const la = sid && $("#toc a[href='#" + sid + "']"); la && la.classList.add("on");
  if (v.id === "home") cur.textContent = ""; else { const ct = $(".chtitle", v), h2 = secs[c] && $("h2", secs[c]); cur.textContent = "Chapter " + v.dataset.ch + " \u00b7 " + (ct ? ct.textContent : "") + (h2 ? "  /  " + (($(".num", h2) || {}).textContent || "") + " \u00b7 " + h2.textContent.replace(($(".num", h2) || {}).textContent || "", "") : ""); }
  if (v.id !== "home" && t.scrollTop + t.clientHeight >= t.scrollHeight - 320) markVisited(+v.dataset.ch);
}
function initChrome() {
  const toc = $("#toc"); addEventListener("scroll", spy, { passive: true }); addEventListener("hashchange", route);
  const open = x => toc.classList.toggle("open", x); $("#menu").onclick = () => open(!toc.classList.contains("open")); $$("#toc a").forEach(a => a.addEventListener("click", () => open(false)));
  addEventListener("keydown", e => { if (e.target.matches("input,select,textarea") || e.ctrlKey || e.metaKey || e.altKey) return; if (e.key === "Escape") open(false); else if (e.key === "c" || e.key === "C") open(!toc.classList.contains("open")); else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const v = activeView(), n = +(v && v.dataset.ch || 0); if (!toc.classList.contains("open") && e.shiftKey) { const to = e.key === "ArrowRight" ? Math.min(NCH, n + 1) : Math.max(0, n - 1); location.hash = to ? "#/ch/" + to : "#/home"; } } });
  const tb = $("#themebtn"), sync = () => tb.textContent = document.documentElement.dataset.theme === "dark" ? "Light" : "Dark"; sync();
  tb.onclick = () => { const d = document.documentElement, n = d.dataset.theme === "dark" ? "light" : "dark"; d.dataset.theme = n; try { localStorage.setItem("gnn_theme", n); } catch (e) {} sync(); setTimeout(() => { $$("[data-w]").forEach(x => { x.innerHTML = ""; initWidget(x); }); }, 0); };
  paintVisited(); route();
}
function initWidget(w) { ({ mp: initMP, wl: initWL, smooth: initSmooth, relgt: initRelGT })[w.dataset.w] && ({ mp: initMP, wl: initWL, smooth: initSmooth, relgt: initRelGT })[w.dataset.w](w); }
function boot() {
  let th = "light"; try { th = localStorage.getItem("gnn_theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); } catch (e) {} document.documentElement.dataset.theme = th;
  $$("[data-w]").forEach(initWidget); const q = $("#quiz"); if (q) initQuiz(q, QUIZ);
  initChrome(); if (window.renderMathInElement) renderMathInElement(document.body, { delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }], throwOnError: false });
}
