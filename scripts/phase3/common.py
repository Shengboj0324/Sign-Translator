"""Phase 3 local tests: shared loaders for A5's stored D20 reads (report only; local files fetched read-only from R2).

Data: round20/comp-a5/draw{1..8}-attempt1-{margin0,top10}.json and their -shard0.json (summary a5-summary.json sha 4f3d1f38).
Never C20, the reserve, How2Sign test or c00."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

REPO = Path(os.path.expanduser("~/src/Sign-Translator"))
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
SCRATCH = Path(os.environ.get("PHASE3_SCRATCH", "/private/tmp/claude-501/s/211360666117/scratchpad/phase3"))
DATA = SCRATCH / "data"
OUT = SCRATCH / "out"
DRAWS = tuple(range(1, 9))
ARMS = ("top10", "margin0")
P, T, BP, B = "core_crossfade@predicted", "core_crossfade", "blank@predicted", "blank"
SUMMARY_SHA = "4f3d1f38bfb6"
FPS = 24.


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_arm(draw: int, arm: str):
    """(merged report, shard) of one draw's arm; checks the shard belongs to the report."""
    r = json.loads((DATA / f"draw{draw}-attempt1-{arm}.json").read_text())
    s = json.loads((DATA / f"draw{draw}-attempt1-{arm}-shard0.json").read_text())
    if [c["sign"] for c in sorted(s["clips"], key=lambda c: c["clip"])] != r["signs"]:
        raise SystemExit(f"draw {draw} {arm}: shard clips differ from the report")
    if r["settings"]["round20"]["word_cache"]["draw"] != draw:
        raise SystemExit(f"draw {draw} {arm}: cache of draw {r['settings']['round20']['word_cache']['draw']}")
    return r, sorted(s["clips"], key=lambda c: c["clip"])


def load_all(arms=ARMS):
    if sha(DATA / "a5-summary.json")[:12] != SUMMARY_SHA:
        raise SystemExit("a5-summary.json is not the stored 4f3d1f38")
    out = {a: {d: load_arm(d, a) for d in DRAWS} for a in arms}
    refs = out[arms[0]][1][0]["references"]
    for a in arms:
        for d in DRAWS:
            if out[a][d][0]["references"] != refs:
                raise SystemExit("draws read different sentences")
    return out


def ll(report, form) -> np.ndarray:
    return np.array([np.nan if x is None else float(x) for x in report["likelihood"]["per_form"][form]])


def t_ci(v):
    from scipy import stats
    v = np.asarray(v, float)
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - h), float(v.mean() + h)]


def r4(x):
    if isinstance(x, (list, tuple)):
        return [r4(y) for y in x]
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_json(name: str, obj) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(r4(obj), indent=1))
    print(p, sha(p)[:12], flush=True)
    return p
