import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import av
recs = d20(); mem = members()
tot = {"front": 0, "side": 0}; miss = []
for r in recs:
    f = r["sign"]; s = f.replace("-rgb_front", "-rgb_side")
    for v, n in (("front", f), ("side", s)):
        if n not in mem[v]: miss.append((v, n))
        else: tot[v] += mem[v][n]["size"]
print("missing", miss, "bytes", tot)
out = W2 + "vid/probe"; os.makedirs(out, exist_ok=True)
r = recs[0]; f = r["sign"]; s = f.replace("-rgb_front", "-rgb_side")
for v, n in (("front", f), ("side", s)):
    z = open_zip(v); b = z.read(mem[v][n]["name"])
    assert hashlib.sha256(b).hexdigest() == mem[v][n]["sha256"]
    p = f"{out}/{v}.mp4"; open(p, "wb").write(b)
    with av.open(p) as c:
        st = c.streams.video[0]
        ts = [float(fr.pts * fr.time_base) for fr in c.decode(st)]
        print(v, n, st.codec_context.width, st.codec_context.height, float(st.average_rate), len(ts), ts[0], ts[-1])
