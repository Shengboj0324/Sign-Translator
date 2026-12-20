# The two-view pipeline's own per-session lag (epipolar synchronisation, scripts/triangulate_how2sign_sessions.py) for D20
# sentences, from its stored shard reports; only D20 entries are kept.
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
c = s3(); B = bucket()
P = "acquisition/2026-10-17-v1/derived/full-v1/how2sign-two-view-v1/reports/"
keys = []
tok = None
while True:
    kw = dict(Bucket=B, Prefix=P) | (dict(ContinuationToken=tok) if tok else {})
    r = c.list_objects_v2(**kw); keys += [o["Key"] for o in r.get("Contents", [])]
    if not r.get("IsTruncated"): break
    tok = r["NextContinuationToken"]
want = {r["sign"][:-len("-rgb_front")] for r in d20()}
found = {}
first = None
for k in keys:
    rep = json.loads(c.get_object(Bucket=B, Key=k)["Body"].read())
    if first is None:
        first = {kk: type(v).__name__ for kk, v in rep.items()}
        g0 = next(iter(rep.get("gates", {}).values()), {})
        print("report keys", first, "gate keys", list(g0.keys()), "sync entry", (g0.get("sync") or [{}])[0].keys() if g0.get("sync") else None)
    for session, g in rep.get("gates", {}).items():
        for s in g.get("sync") or []:
            name = s.get("sentence")
            if name and any(name.startswith(w) or w.startswith(name) for w in [name]) and name.replace("-rgb_front", "") in want:
                found[name.replace("-rgb_front", "")] = dict(session=session, lag_frames=s.get("lag_frames"), velocity_lag_frames=s.get("velocity_lag_frames"),
                                                             passed=s.get("passed"), gate_passed=g.get("passed"), time_scale=g.get("time_scale"), report=k.rsplit("/", 1)[1])
json.dump(found, open(W2 + "data/tv_lags.json", "w"), indent=1)
print("reports", len(keys), "d20 found", len(found))
