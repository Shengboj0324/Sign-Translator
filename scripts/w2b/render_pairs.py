# W2(b) visual check: before/after avatar renders of stored generated states (official form, non-rater D20 sentences,
# rebuilt exactly; gen_rebuild.py). "before" is the official state; "after" is the same state through
# composition_v2.finger_filter_state at the W2(b) filter (1.9 Hz, order 1). Both go through scripts/render_avatar.py unchanged
# (its own render-side filter included), one at a time under nice. Writes renders/<clip>-{before,after}/ and a side-by-side preview.
import os, sys, json, glob, subprocess, hashlib
WT = os.path.expanduser("~/src/Sign-Translator/.claude/worktrees/agent-a5345fdb811ea148c")
sys.path[:0] = [WT, WT + "/scripts"]
from signtranslator.pose.multichannel import MultichannelMotion
from signtranslator.generation.composition_v2 import finger_filter_state, FINGER_FILTER_W2B, FINGER_FILTER_EDGE

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/"
CLIPS = [int(x) for x in sys.argv[1].split(",")]
idx = {}
for f in glob.glob(D + "data/gen/index_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if not r.get("empty"):
            idx[r["clip"]] = r
os.makedirs(D + "renders/states", exist_ok=True)
for c in CLIPS:
    r = idx[c]
    s = MultichannelMotion.load(D + f"data/gen/{c:03d}.npz", expected_sha256=r["state_sha256"])
    after = finger_filter_state(s, FINGER_FILTER_W2B[0], order=FINGER_FILTER_W2B[1])
    edge = finger_filter_state(s, FINGER_FILTER_EDGE[0], order=FINGER_FILTER_EDGE[1])
    shas = {"before": s.save(D + f"renders/states/{c:03d}-before.npz"), "after": after.save(D + f"renders/states/{c:03d}-after.npz"),
            "edge": edge.save(D + f"renders/states/{c:03d}-edge.npz")}
    assert shas["before"] == r["state_sha256"]
    for kind in ("before", "after", "edge"):
        out = D + f"renders/{c:03d}-{kind}"
        if os.path.exists(out + "/verification.json"):
            continue
        cmd = ["nice", "-n", "10", sys.executable, WT + "/scripts/render_avatar.py", "--state", D + f"renders/states/{c:03d}-{kind}.npz",
               "--sha256", shas[kind], "--out-dir", out, "--allow-inferred",
               "--blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    json.dump(dict(clip=c, sign=r["sign"], text=r["text"], words=r["words"], state_sha256=shas, filters=dict(after=list(FINGER_FILTER_W2B), edge=list(FINGER_FILTER_EDGE))),
              open(D + f"renders/{c:03d}-meta.json", "w"), indent=1)
    print("done", c, flush=True)
