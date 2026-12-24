import subprocess, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
h = open(os.path.join(ROOT, "index.html"), encoding="utf8").read(); W = int(os.environ.get("W", 1280)); H = int(os.environ.get("H", 2400)); theme = os.environ.get("THEME", "")
for spec in sys.argv[1:]:
    ch, sid = spec.split(":")
    js = f"document.querySelectorAll('.view:not([hidden]) section').forEach(s=>{{if(s.id!=='{sid}')s.style.display='none'}});document.querySelectorAll('.chhead,.chnav').forEach(e=>e.style.display='none');" + (f"document.documentElement.dataset.theme='{theme}';" if theme else "") + "window.scrollTo(0,0)"
    t = f"<script>location.hash='#/ch/{ch}';addEventListener('load',()=>setTimeout(()=>{{{js}}},3000))</script>"
    p = os.path.join(ROOT, "_shot.html"); open(p, "w", encoding="utf8").write(h.replace("</body>", t + "</body>"))
    out = os.path.join(ROOT, "shots", f"e_{sid}.png")
    subprocess.run([r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}", "--virtual-time-budget=18000", f"--screenshot={out}", "file:///" + p.replace("\\", "/")], capture_output=True)
    print(out, os.path.getsize(out))
os.remove(os.path.join(ROOT, "_shot.html"))
