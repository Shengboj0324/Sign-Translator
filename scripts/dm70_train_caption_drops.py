"""The DailyMoth train filter's caption check (review B1/B2): a **local** step on the Mac, never on a pod.

It reads the mirror's ``manifests.tar.gz`` (3.75 MB, SHA-256 checked against the pinned mirror ``MANIFEST.json``), applies the same
episode/day/week filter as ``scripts/build_dm70_train_filtered.py`` (``kept_rows``), and tests every kept ``train.tsv`` caption and
every kept ``srt_data.tsv`` caption with the declared fresh-set rule's own matcher (``reports/dm70_fresh_set_rule.md`` section 4,
``dm70_fresh_set.NearIndex``: exact, one-edit, word 5-gram Jaccard >= 0.8, containment), **in both directions**
(``dailymoth.caption_hits``), against:
- the three pinned evaluation sets (``dailymoth.PINNED_EVAL_TEXT_SETS``: ``dm70-fresh-v1-test``, ``dm70-fresh-v1-dev``,
  ``fleurs-devtest-fresh-v1``), SHA-checked;
- the protected keyed-hash copies of C20 and the rater draw (``dm70_fresh_set.PROTECTED_COPIES``), checked by
  ``dm70_fresh_set.protected_index`` (pins, key id, source); captions are hashed with the same secret.

The secret is read **by path** (``--secret-file``, outside the repository) and never printed or written. The output,
the drop list, holds clip names and SRT row ids (``episode<TAB>start<TAB>end``) only, no text, with the input pins, the SHA-256 of
the checked row lists (so the pod build can prove it checks the same rows) and the secret's key id. It is deterministic: rerunning
with the same inputs and code gives the same bytes.

**The list is private.** A clip one edit from a protected text reveals that text, and a containment hit reveals a fresh-test member,
so the list never enters the (public) repository and nothing here prints a clip name. ``--write`` stores it in ``PRIVATE_FILE``
(``~/.sign-translator-ops/private/``, mode 600); ``--upload`` stores it write-once on R2 at ``dailymoth.CAPTION_DROPS_KEY``. The
repository pins only its SHA-256 (``dailymoth.CAPTION_DROPS_SHA256``) and counts; the pod build fetches it by that pin. (The key id,
an HMAC of a fixed label under the secret, also keeps the pinned SHA-256 from being searched over candidate clip lists.)

    python scripts/dm70_train_caption_drops.py --store r2 --secret-file ~/.sign-translator-ops/secrets/dm70_fresh_v1.secret [--write] [--upload]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402

PRIVATE_FILE = Path("~/.sign-translator-ops/private/dm70_train_caption_drops.json").expanduser()

RULE = ("reports/dm70_fresh_set_rule.md section 4 (dm70_fresh_set.NearIndex: exact; one-edit; word 5-gram Jaccard >= 0.8; containment "
        ">= 0.8 of the query's 5-grams, query >= 6 tokens), both directions (training caption vs each evaluation text, and each "
        "evaluation text vs each training caption)")


def protected_texts(fstore, secret: bytes) -> list[tuple]:
    """The keyed token tuples of the protected copies, after the rule's own checks (``protected_index``: pins, key id, source)."""
    import dm70_fresh_set as F
    F.protected_index(fstore, secret)
    out = []
    for pin in F.PROTECTED_COPIES.values():
        out += [tuple(t) for t in json.loads(F.pinned(fstore, pin))["texts"]]
    return out


def plan(store, secret: bytes, log=print) -> bytes:
    """The drop list's bytes. Prints counts only."""
    import build_dm70_train_filtered as B
    import dm70_fresh_set as F
    archives = B.mirror_archives(store)
    man, manifests_sha = B.read_manifests(store, archives)
    rows = B.kept_rows(man, log)
    fstore = F.GuardedStore(store)                      # the fresh-set builder's own read guard: pins and hashed copies only
    sets = {n: fstore.get(D.PINNED_EVAL_TEXT_KEYS[n]) for n in D.PINNED_EVAL_TEXT_SETS}
    train = [r.split("\t") for r in rows["train_rows"]]
    srt = [r.split("\t") for r in rows["srt_rows"]]
    if any(len(r) != 3 for r in train) or any(len(r) != 4 for r in srt):
        raise SystemExit("a kept train.tsv row without 3 columns or srt_data.tsv row without 4")
    srt_ids = [B.srt_id(r) for r in rows["srt_rows"]]
    captions = [r[2] for r in train] + [r[3] for r in srt]
    hits = D.caption_hits(captions, sets, protected=(protected_texts(fstore, secret), secret))
    n = len(train)
    clips = [dict(clip=train[i][0], reason=why) for i, why in hits if i < n]
    srt_hits = [dict(id=srt_ids[i - n], reason=why) for i, why in hits if i >= n]
    dup = collections.Counter(srt_ids)
    if any(dup[d["id"]] != 1 for d in srt_hits):
        raise SystemExit("a matched SRT row id is not unique among the kept rows: it cannot be dropped by id")
    reasons = collections.Counter(d["reason"] for d in clips + srt_hits)
    code = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
            for f in ("scripts/dm70_train_caption_drops.py", "scripts/dm70_fresh_set.py", "scripts/build_dm70_train_filtered.py")}
    doc = dict(kind="dm70-train-caption-drops", rule=RULE, manifests_sha256=manifests_sha, mirror_manifest_sha256=B.MIRROR_MANIFEST[1],
               eval_episodes_sha256=D.EVAL_EPISODES_SHA256, eval_sets=dict(D.PINNED_EVAL_TEXT_SETS),
               protected_copies={k: p[1] for k, p in F.PROTECTED_COPIES.items()}, protected_key_id=F.key_id(secret),
               week_excluded_episodes=list(D.WEEK_EXCLUDED_EPISODES),
               checked=dict(train_rows=len(train), srt_rows=len(srt), train_rows_sha256=B.ids_sha256(r[0] for r in train),
                            srt_rows_sha256=B.ids_sha256(srt_ids)),
               clips=sorted(clips, key=lambda d: d["clip"]), srt_rows=sorted(srt_hits, key=lambda d: d["id"]),
               counts_by_reason=dict(sorted(reasons.items())), code_sha256=code)
    body = json.dumps(doc, indent=1, sort_keys=True).encode() + b"\n"
    log(json.dumps(dict(checked=doc["checked"]["train_rows"] + doc["checked"]["srt_rows"], clips_dropped=len(clips),
                        srt_rows_dropped=len(srt_hits), counts_by_reason=doc["counts_by_reason"],
                        sha256=hashlib.sha256(body).hexdigest())))
    return body


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    p.add_argument("--secret-file", required=True, help="path only; the secret is never printed or written")
    p.add_argument("--write", action="store_true", help=f"write {PRIVATE_FILE} (private, outside the repository)")
    p.add_argument("--upload", action="store_true", help=f"store write-once on R2 at {D.CAPTION_DROPS_KEY} (private)")
    a = p.parse_args(argv)
    import dm70_fresh_set as F
    from train_text_to_motion import make_store
    secret = F.read_secret(a.secret_file)
    store = make_store(a.store)
    body = plan(store, secret)
    if a.write:
        write_private(body)
    if a.upload:
        import build_dm70_train_filtered as B
        B.write_once(store, D.CAPTION_DROPS_KEY, body)
    return 0


def write_private(body: bytes, path: Path = PRIVATE_FILE) -> Path:
    """Write the list outside the repository only (mode 600 in a mode-700 directory)."""
    path = Path(path).expanduser().resolve()
    if ROOT.resolve() == path or ROOT.resolve() in path.parents:
        raise SystemExit("the caption drop list is private: never write it inside the repository")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.write_bytes(body)
    path.chmod(0o600)
    return path


if __name__ == "__main__":
    raise SystemExit(main())
