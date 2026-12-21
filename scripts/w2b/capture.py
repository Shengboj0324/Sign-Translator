# W2(b): 3D-LEX (mocap + gloves) dominant-hand finger speed through each candidate filter, as hand_motion_compare reads it
# (admission by usable_channels(record, "skeleton"), 24 fps, dominant by arm travel). Raw must reproduce 0.3609.
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filt
from filt import FILTERS, apply, mean_speed, FPS, H
import numpy as np
from evaluate_text_to_motion import at_rate
from train_text_to_motion import make_store
from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample, usable_channels

OUT = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/capture.json"
CACHE = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/cache-capture"


def main():
    store = make_store("r2")
    records = json.loads(store.get(H.CAPTURE_MANIFEST))["records"]
    cache = ContentCache(CACHE, 1_500_000_000)
    rows = []
    t0 = time.time()
    for r in records:
        if not usable_channels(r, "skeleton"):
            continue
        s = at_rate(load_sample(r, "skeleton", cache=cache, fetch=store.get), FPS)
        sp, rawrows, travel = {}, {}, {}
        for side in ("Left", "Right"):
            values, mask = H.hand_channel(s, side, False)
            rawrows[side] = H.hand_row(values, mask, side, H.is_capture(s, side))
            travel[side] = H.arm_travel(s, side, False)
            sp[side] = {F: mean_speed(apply(values, mask, F), mask) for F in FILTERS}
        dom = H.dominant_of(rawrows, travel)
        rows.append(dict(sign=r["sign"], dominant=dom, speed=sp, hand_row_speed_raw={k: (v or {}).get("speed_raw") for k, v in rawrows.items()}))
        if len(rows) % 100 == 0:
            print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
    good = [x for x in rows if x["dominant"] in ("Left", "Right") and x["speed"][x["dominant"]]["raw"] is not None]
    dm = {F: float(np.mean([x["speed"][x["dominant"]][F] for x in good])) for F in FILTERS}
    check = float(np.mean([x["hand_row_speed_raw"][x["dominant"]] for x in good]))
    out = dict(records=len(rows), dominant_clips=len(good), dominant_mean=dm, hand_row_raw_mean=check, rows=rows)
    json.dump(out, open(OUT, "w"))
    print(json.dumps(dict(dm=dm, check=check, n=len(good))), flush=True)


if __name__ == "__main__":
    main()
