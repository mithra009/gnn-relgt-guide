import subprocess, re, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
h = open(os.path.join(ROOT, "index.html"), encoding="utf8").read()
t = """<script>window.__err=[];addEventListener('error',e=>__err.push(e.message+' @'+e.lineno));
setTimeout(()=>{try{
const out={errs:__err.length?__err:0,widgets:[...document.querySelectorAll('[data-w]')].map(w=>w.dataset.w+':'+w.children.length),
quiz:document.querySelectorAll('#quiz .q').length,katex:document.querySelectorAll('.katex').length,katexErr:document.querySelectorAll('.katex-error').length,
sections:document.querySelectorAll('main section').length,tocLinks:document.querySelectorAll('#toc a').length,views:document.querySelectorAll('.view').length,visible:[...document.querySelectorAll('.view')].filter(v=>!v.hidden).map(v=>v.id),rows:document.querySelectorAll('.chrow').length,eqx:document.querySelectorAll('details.eqx').length,
placeholders:(document.body.innerText.match(/\\u27e6|\\u27e7|\\{\\{|NaN|undefined/g)||[]).length,imgs:[...document.images].map(i=>i.complete&&i.naturalWidth>0?1:0).join('')};
document.title='RESULT '+JSON.stringify(out)}catch(e){document.title='EXC '+e.message}},9000)</script>"""
p = os.path.join(ROOT, "smoke.html"); open(p, "w", encoding="utf8").write(h.replace("</body>", t + "</body>"))
r = subprocess.run([r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "--headless=new", "--disable-gpu", "--virtual-time-budget=14000", "--dump-dom", "file:///" + p.replace("\\", "/")], capture_output=True, text=True, encoding="utf8")
m = re.search(r"<title>(.*?)</title>", r.stdout, re.S); print(m.group(1)[:1200] if m else (r.stdout[:300] + r.stderr[:300])); os.remove(p)
