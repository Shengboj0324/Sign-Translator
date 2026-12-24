"""Re-trace the RC0 demo v1 sentences (docs/RC0_DEMO.md) with a meaning-trace version: plans only, no rendering.

    meaning_trace_rc0_demo.py --version v2 --output reports/meaning_trace_v2_rc0_demo.json

Reads ``renders/rc0-demo-v1/INDEX.json`` and each item's stored record (``<prefix>/avatar.json``, checked against the
index's SHA-256) from R2 (read-only), takes the record's selection rows (the plan as rendered) and, for the NMM
illustration arm, the NMM layer's scopes on that plan, and traces them. The stored v1 verdict is re-derived first: a
mismatch stops the run (the code here no longer traces as the demo did).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

INDEX_KEY = "renders/rc0-demo-v1/INDEX.json"
KIND = "meaning-trace-rc0-demo-v1"


def retrace(rec: dict, version: str) -> dict:
    """(v1 verdict, ``version``'s trace) of one stored record's plan."""
    from signtranslator.planning import meaning_trace as mt
    rows, words = rec["selection"]["rows"], rec["selection"]["entries"]
    scopes = mt.nmm_scopes(rec["text"], rows, words) if rec.get("nmm") and words else None
    v1 = mt.meaning_trace(rec["text"], rows, scopes=scopes, selector=rec["meaning_guard"].get("selector"))
    return v1, mt.meaning_trace(rec["text"], rows, scopes=scopes, version=version)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--version", default="v2", choices=("v1", "v2"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists: refusing to overwrite")
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.planning import meaning_trace as mt
    store = R2Store(os.environ)
    raw = store.get(INDEX_KEY)
    index = json.loads(raw)
    out = []
    for item in index["items"]:
        body = store.get(item["prefix"] + "/avatar.json")
        if hashlib.sha256(body).hexdigest() != item["record_sha256"]:
            raise SystemExit(f"{item['prefix']}/avatar.json does not match the index")
        rec = json.loads(body)
        v1, tr = retrace(rec, args.version)
        if v1["guard"]["status"] != rec["meaning_guard"]["status"] or mt.describe(v1) != rec["meaning_guard"]["summary"]:
            raise SystemExit(f"{item['id']} {item['arm']}: the stored v1 verdict is not re-derived")
        out.append(dict(id=item["id"], arm=item["arm"], text=rec["text"], words=rec["selection"]["entries"],
                        nmm=bool(rec.get("nmm")), record_sha256=item["record_sha256"],
                        v1=dict(status=v1["guard"]["status"], summary=mt.describe(v1)),
                        traced=dict(version=tr["version"], status=tr["guard"]["status"], summary=mt.describe(tr),
                                    items=[{k: it[k] for k in ("type", "subtype", "text", "state", "critical")}
                                           for it in tr["items"] if it["type"] in ("question", "suggestion",
                                                                                     "named_entity")])))
        print(f"{item['id']}\t{item['arm']}\tv1 {v1['guard']['status']}\t{args.version} {mt.describe(tr)}", flush=True)
    report = dict(kind=KIND, version=mt.VERSIONS[args.version], index=dict(key=INDEX_KEY,
                  sha256=hashlib.sha256(raw).hexdigest()), plans_only=True, items=out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x") as f:
        f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
