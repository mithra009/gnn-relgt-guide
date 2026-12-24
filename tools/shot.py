import subprocess, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
h = open(os.path.join(ROOT, "index.html"), encoding="utf8").read(); os.makedirs(os.path.join(ROOT, "shots"), exist_ok=True)
width = int(os.environ.get("W", 1400)); height = int(os.environ.get("H", 1100))
for spec in sys.argv[1:]:
    ident, _, off = spec.partition("+"); off = int(off or 0)
    t = f"<script>addEventListener('load',()=>setTimeout(()=>{{document.documentElement.style.scrollBehavior='auto';const e=document.getElementById('{ident}');window.scrollTo(0,e.getBoundingClientRect().top+scrollY-10+{off});}},3000))</script>"
    p = os.path.join(ROOT, "_shot.html"); open(p, "w", encoding="utf8").write(h.replace("</body>", t + "</body>"))
    out = os.path.join(ROOT, "shots", f"{ident}{'_'+str(off) if off else ''}_{width}.png")
    subprocess.run([r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},{height}", "--virtual-time-budget=16000", f"--screenshot={out}", "file:///" + p.replace("\\", "/")], capture_output=True)
    print(out, os.path.getsize(out))
os.remove(os.path.join(ROOT, "_shot.html"))
