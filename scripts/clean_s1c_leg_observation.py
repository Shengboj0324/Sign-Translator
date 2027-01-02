"""Clean retrain stage 1c, report only: the share of leg cells (LeftThigh, LeftShin, RightThigh, RightShin of ``body``)
observed in the clean prior mix, per corpus, on the 20 clips of each corpus with the smallest SHA-256(sign)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
LEGS = ("LeftThigh", "LeftShin", "RightThigh", "RightShin")
CORPORA = ("how2sign-two-view-text-v1", "asllrp-dai2-plan-v2", "rit-text-r6", "asllvd-text-v1")


def main() -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    from evaluate_text_to_motion import load_state
    import clean_s2_refits as R
    s = R2Store(os.environ)
    m = R.manifest_at(s, *R.CLEAN_MIX)
    out = dict(kind="clean-s1c-leg-observation", clips_per_corpus=20, corpora={})
    for corp in CORPORA:
        recs = sorted([r for r in m["records"] if r.get("corpus") == corp], key=lambda r: hashlib.sha256(r["sign"].encode()).hexdigest())[:20]
        shares = []
        for r in recs:
            st = load_state(s, r["continuous"]["state_key"], r["continuous"]["state_sha256"])
            b = st.channels["body"]
            idx = [i for i, lab in enumerate(b.labels) if lab in LEGS]
            shares.append(float(np.asarray(b.valid)[:, idx].mean()))
        out["corpora"][corp] = dict(leg_cells_observed_share=round(float(np.mean(shares)), 3), clips_with_any=int(sum(x > 0 for x in shares)))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
