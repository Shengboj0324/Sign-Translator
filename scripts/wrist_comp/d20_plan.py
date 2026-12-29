"""Wrist composition research, step 1 (report only, local, read-only): RC0 candidate v5's words and frames on D20.

D20 is the development set every Round 20 composition decision was selected on (500 How2Sign val sentences, sha d311703b...).
For each sentence: ``rc_translate.plan_text`` + ``rc_translate.lmiss_form`` on candidate v5's bundle (the entry point's own plan
path: R+P+L words, T* frames), and which entries the bundle's word caches lack. Text only: nothing composed, no instrument.

Writes one JSON (refuses to overwrite). Nothing is written to the store.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
EVAL_MIX = f"{O}/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"


def d20_records(store) -> list[dict]:
    from comp_a_lib import D20_KEY, D20_SHA, check_d20_payload, require_d20
    from round20_lib import load_sentence_set
    from s2_lib import check_read_records, load_manifest_at
    require_d20(D20_KEY, D20_SHA)
    manifest = load_manifest_at(store, EVAL_MIX, EVAL_MIX_SHA)
    raw = store.get(D20_KEY)
    if hashlib.sha256(raw).hexdigest() != D20_SHA:
        raise SystemExit("D20 differs from its pin")
    payload = json.loads(raw)
    check_d20_payload(payload)
    val = load_sentence_set(payload, manifest, EVAL_MIX, EVAL_MIX_SHA)[:500]
    check_read_records(val)
    return val


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    from rc0_candidate_v5_check import bundle_v5
    import scripts.rc_translate as rc
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    from train_text_to_motion import make_store
    val = d20_records(make_store("r2"))
    rows, missing = [], set()
    for i, r in enumerate(val):
        text = r["text"]
        plan = rc.plan_text(bundle, text)
        if not plan["entries"]:
            rows.append(dict(clip=i, sign=r["sign"], text=text, empty=True))
            continue
        try:
            lm = rc.lmiss_form(bundle, config, text, plan)
        except SystemExit as e:
            rows.append(dict(clip=i, sign=r["sign"], text=text, error=str(e)))
            continue
        absent = sorted({e for e in lm["words"] if e not in bundle["words"]})
        missing.update(absent)
        rows.append(dict(clip=i, sign=r["sign"], text=text, words=lm["words"], frames=lm["frames"], vt_frames=lm["vt_frames"],
                         official_frames=lm["official_frames"], base_words=lm["base_words"], base_frames=lm["base_frames"],
                         changed=lm["changed"], sign_cores=lm["sign_cores"], plan_cores=lm["plan_cores"],
                         floor_needs=lm["floor_needs"], mapped=lm["mapped_rows"], modality=lm["modality_rows"],
                         selection=plan["selection"], absent=absent,
                         ref_state=[r["continuous"]["state_key"], r["continuous"]["state_sha256"]]))
        if (i + 1) % 50 == 0:
            print(i + 1, len(missing), flush=True)
    out = dict(kind="wrist-comp-d20-plan", config=config["name"], config_sha256=rc.canonical_sha256(config),
               sentences=len(rows), missing_entries=sorted(missing), rows=rows)
    data = json.dumps(out, default=str).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), len(missing), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
