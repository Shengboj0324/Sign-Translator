"""Fetch A5's stored reports (read-only) to local scratch; print sha256 of each."""
import os, sys, hashlib
sys.path.insert(0, os.path.expanduser("~/src/Sign-Translator"))
from signtranslator.data.text_motion_dataset import R2Store
st = R2Store(os.environ)
OUT = sys.argv[1]
P = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/comp-a5/"
keys = ["a5-summary.json"]
for d in range(1, 9):
    keys += [f"draw{d}-attempt1-margin0.json", f"draw{d}-attempt1-margin0-shard0.json", f"draw{d}-attempt1-top10.json",
             f"draw{d}-attempt1-top10-shard0.json", f"draw{d}-cache/attempt1/index.json", f"draw{d}-extra/attempt1/index.json"]
for k in keys:
    dst = os.path.join(OUT, k.replace("/", "__"))
    if not os.path.exists(dst):
        b = st.get(P + k)
        with open(dst, "xb") as f:
            f.write(b)
    b = open(dst, "rb").read()
    print(hashlib.sha256(b).hexdigest()[:12], len(b), k, flush=True)
