import os, sys, hashlib
sys.path.insert(0, os.path.expanduser("~/src/Sign-Translator"))
from signtranslator.data.text_motion_dataset import R2Store
st = R2Store(os.environ)
OUT = sys.argv[1]
for k in sys.argv[2:]:
    dst = os.path.join(OUT, k.replace("/", "__"))
    if not os.path.exists(dst):
        b = st.get(k)
        with open(dst, "xb") as f: f.write(b)
    b = open(dst, "rb").read()
    print(hashlib.sha256(b).hexdigest(), len(b), k, flush=True)
