"""Generate, with RC0 candidate v5's own recipe (rc_translate.generate_entries: entry seeds, 16 samples, v3d's choice, CPU),
the D20 entries the bundle's caches lack, so the D20 rebuild has every word the entry point would sign. Kept in the entry point's
own local word cache (``--work-dir``/generated/<recipe>/); nothing is written to the store."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

if __name__ == "__main__":
    plan = json.loads(Path(sys.argv[1]).read_text())
    work = Path.home() / ".cache/sign-translator/rc"
    from rc0_candidate_v5_check import bundle_v5
    import scripts.rc_translate as rc
    config, bundle, _, rstore = bundle_v5(work)
    states, rows = rc.resolve_words(plan["missing_entries"], bundle, config, rstore, work, missing="generate", device="cpu")
    print(json.dumps({e: {k: r[k] for k in ("state_sha256", "index", "score", "source")} for e, r in rows.items()}, indent=1))
