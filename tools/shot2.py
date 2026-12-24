import subprocess, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
h = open(os.path.join(ROOT, "index.html"), encoding="utf8").read(); os.makedirs(os.path.join(ROOT, "shots"), exist_ok=True)
W = int(os.environ.get("W", 1300)); H = int(os.environ.get("H", 2000))
for ident in sys.argv[1:]:
    t = f"<script>addEventListener('load',()=>setTimeout(()=>{{document.querySelectorAll('main section').forEach(s=>{{if(s.id!=='{ident}')s.style.display='none'}});document.getElementById('prog').style.display='none';window.scrollTo(0,0)}},2500))</script>"
    p = os.path.join(ROOT, "_shot.html"); open(p, "w", encoding="utf8").write(h.replace("</body>", t + "</body>"))
    out = os.path.join(ROOT, "shots", f"s_{ident}_{W}.png")
    subprocess.run([r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}", "--virtual-time-budget=16000", f"--screenshot={out}", "file:///" + p.replace("\\", "/")], capture_output=True)
    print(out, os.path.getsize(out))
os.remove(os.path.join(ROOT, "_shot.html"))
