"""Recogniser v3 data definition (docs/NEXT_PHASE_PLAN.md, "Instrument finding and the recogniser v3 plan").

One label space (the ASL Citizen glosses: the primary manifest's, or a run's stored labels) and several corpora, each
given as ``KEY@SHA:MAPPING[:WEIGHT]`` and each mapped into that label space exactly:

- ``label``: the record's ``gloss.label`` is itself a label (ASL Citizen);
- ``asllex``: the record's ``gloss.asl_lex_code`` names exactly one label among the primary manifest's records carrying
  that code (Sem-Lex; ASL Citizen alike). Codes ``""`` and ``"NA"`` map nothing;
- ``signbank``: the Sign Bank gloss maps to exactly one label through the ``method == "exact"`` entries of the Sign Bank
  <-> ASL Citizen gloss map (ASLLVD, RIT; recogniser v2's rule, ``train_sign_recognizer.with_extra_corpus``);
- ``upper``: the record's ``gloss.label`` upper-cased is a label, spelled exactly (WLASL);
- ``entry``: the record's English text as the generator's vocabulary writes an entry (``compositional.normalise``,
  words joined by one space), upper-cased, is a label (``entry_label_of``). This is the release-clean label space: the
  labels are the generator's own word entries, so no other corpus's gloss list or gloss map is needed
  (``round20_lib.entry_label`` finds an entry's label by the same rule).

A spec may restrict a mixed manifest to one of its corpora (``KEY@SHA:MAPPING:WEIGHT:corpus=NAME``, ``filter_corpus``),
so the generator's own training mix can serve its isolated corpora one by one.

**Release-clean data** (``release_check``; the first public build, docs/NEXT_PHASE_PLAN.md and
reports/release_licence_audit.md): every labelled corpus must be in ``RELEASE_LABELLED_CORPORA`` (ASLLVD and RIT
citation signs, both ASLLRP / DAI 2, read through the generator mix's text records) with the ``entry`` mapping, and
any other corpus the run touches (the conform template) in ``RELEASABLE_CORPORA`` (those two, ASLLRP plan lines and
How2Sign). ASL Citizen, ASL STEM Wiki, Sem-Lex, WLASL, YouTube-ASL, the NVIDIA set and DAI-only material outside
ASLLRP are refused, and so are the ``label``, ``asllex``, ``signbank`` and ``upper`` mappings, which all reach the
ASL Citizen label space or a research-only corpus.

Partitions: ``train`` stays ``train``; ``val`` is split into ``select:<corpus>`` (checkpoint selection) and
``gate:<corpus>`` (the instrument gates; ``split_validation``: signer-disjoint halves where the corpus validates on
two or more signers); every clip (train or val) of a held-out signer (``--holdout-signers corpus:id,id``) becomes
``holdout:<corpus>``; excluded signers (``--exclude-signers``) are dropped. A corpus with source video URLs (WLASL)
loses multi-label videos, training clips whose video is also a test or validation clip, and glosses recorded with
several variants (``video_hygiene``), each drop counted.
The ``test`` and ``heldout_official`` partitions are dropped before anything else and never reach a dataset, and no
How2Sign signer-9 record (component ``c00``, the generator's final-test signer) may be loaded: ``check_loadable`` is the
hard guard, applied when the data are assembled and again on every load.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass
import hashlib
import json
import re
from typing import Callable, Iterable, Mapping

MAPPINGS = ("label", "asllex", "signbank", "upper", "entry")
FORBIDDEN_PARTITIONS = ("test", "heldout_official")
HOW2SIGN_TEST_COMPONENTS = ("c00",)          # How2Sign signer 9's component: the generator's untouched final test
HOW2SIGN_TEST_SIGNERS = ("9", "h2s-9")
NO_CODE = ("", "NA", None)
_SHA = re.compile(r"^[0-9a-f]{64}$")
_CORPUS_FILTER = re.compile(r"^corpus=([A-Za-z0-9._-]+)$")
# The first public build is How2Sign + ASLLRP only (licensing review, 2026-10-24). Corpus names as the manifests write
# them: the generator mix's ASLLRP-family text corpora, the ASLLRP sign manifests, ASLLRP plan lines and How2Sign.
RELEASABLE_CORPORA = frozenset({"asllvd-text-v1", "rit-text-r6", "asllvd-dai2-signs-v1", "rit-dai2-signs-v2",
                                "asllrp-dai2-plan-v2", "how2sign-two-view-text-v1"})
# Corpora a release-clean recogniser may take labels from: isolated ASLLRP citation signs whose records carry the
# generator's English entry text (round10-mixed-v1's asllvd-text-v1 and rit-text-r6).
RELEASE_LABELLED_CORPORA = frozenset({"asllvd-text-v1", "rit-text-r6"})
# Tokenizers whose own training data is releasable, by checkpoint key (d2 was trained on round3c-mixed-v1, which holds
# YouTube-ASL, and is not listed). T-c′: clean retrain stage 1b's GO (verdict b7d77018…, reports/clean_retrain_stage1b.md),
# trained with --release-clean on clean-tok-core-v1 (22a79baa…); listed for stage 2 (reports/clean_retrain_stage2_rule.md).
RELEASE_CLEAN_TOKENIZER_SHA256 = {
    "training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt":
        "1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94",
}
RELEASE_CLEAN_TOKENIZERS: frozenset = frozenset(RELEASE_CLEAN_TOKENIZER_SHA256)


@dataclass(frozen=True)
class CorpusSpec:
    key: str
    sha256: str
    mapping: str
    weight: float = 1.
    corpus: str | None = None          # a mixed manifest restricted to this corpus (``filter_corpus``); None: all

    def to_dict(self) -> dict:
        out = dict(key=self.key, sha256=self.sha256, mapping=self.mapping, weight=self.weight)
        return dict(out, corpus=self.corpus) if self.corpus is not None else out    # earlier runs' records unchanged


def parse_corpus_spec(text: str) -> CorpusSpec:
    """``KEY@SHA:MAPPING[:WEIGHT[:corpus=NAME]]``; the key may hold ``/`` but not ``@``."""
    usage = f"--corpus {text!r}: expected KEY@SHA:MAPPING[:WEIGHT[:corpus=NAME]]"
    if text.count("@") != 1:
        raise ValueError(usage)
    key, rest = text.split("@")
    parts = rest.split(":")
    if not key or len(parts) not in (2, 3, 4):
        raise ValueError(usage)
    sha, mapping = parts[0], parts[1]
    if not _SHA.fullmatch(sha):
        raise ValueError(f"--corpus {text!r}: {sha!r} is not a SHA-256")
    if mapping not in MAPPINGS:
        raise ValueError(f"--corpus {text!r}: mapping must be one of {MAPPINGS}")
    try:
        weight = float(parts[2]) if len(parts) >= 3 else 1.
    except ValueError:
        raise ValueError(usage) from None
    if not weight > 0 or weight != weight or weight == float("inf"):
        raise ValueError(f"--corpus {text!r}: the weight must be a positive finite number")
    corpus = None
    if len(parts) == 4:
        match = _CORPUS_FILTER.fullmatch(parts[3])
        if not match:
            raise ValueError(usage)
        corpus = match.group(1)
    return CorpusSpec(key, sha, mapping, weight, corpus)


def filter_corpus(manifest: Mapping, name: str | None) -> Mapping:
    """``manifest`` with only the records of corpus ``name`` (``corpus_name``); ``name`` None: unchanged. A filter that
    keeps no record is refused (a misspelt corpus must not train on nothing)."""
    if name is None:
        return manifest
    records = [r for r in manifest["records"] if corpus_name(manifest, r) == name]
    if not records:
        raise ValueError(f"corpus={name}: the manifest holds no record of that corpus")
    return dict(manifest, records=records)


def entry_label_of(record: Mapping) -> str | None:
    """The ``entry`` mapping's label of a record: its text normalised as the generator's vocabulary entries
    (``compositional.normalise``, words joined by one space), upper-cased; None without words."""
    from .compositional import normalise
    words = normalise(record.get("text") or "")
    return " ".join(words).upper() if words else None


def entry_labels(manifests: Iterable[Mapping]) -> list[str]:
    """The release-clean label space: the sorted distinct ``entry_label_of`` labels of the training records (with
    usable continuous channels) of ``manifests``, each already restricted to its corpus."""
    from ..data_engineering.corpus_manifest import usable_channels
    out = set()
    for manifest in manifests:
        for r in manifest["records"]:
            if r.get("partition") != "train" or not usable_channels(r, "continuous"):
                continue
            label = entry_label_of(r)
            if label:
                out.add(label)
    return sorted(out)


def release_check(labelled: Iterable[tuple[str, str]], others: Iterable[str] = ()) -> None:
    """Refuse a release-clean run that touches anything outside the first public build's data: ``labelled`` is
    (corpus name, mapping) per labelled corpus, ``others`` the names of every other corpus read (the conform template).
    Raises ``ValueError`` naming every breach."""
    breaches = []
    for name, mapping in labelled:
        if name not in RELEASE_LABELLED_CORPORA:
            breaches.append(f"{name}: not a release-clean labelled corpus (allowed: {sorted(RELEASE_LABELLED_CORPORA)})")
        if mapping != "entry":
            breaches.append(f"{name}: mapping {mapping!r} (a release-clean run labels by the generator's entries only)")
    for name in others:
        if name not in RELEASABLE_CORPORA:
            breaches.append(f"{name}: not releasable (allowed: {sorted(RELEASABLE_CORPORA)})")
    if breaches:
        raise ValueError("release-clean data refused: " + "; ".join(breaches))


def parse_signer_specs(items: Iterable[str] | None) -> dict[str, tuple[str, ...]]:
    """Repeated ``corpus:id,id`` -> {corpus: sorted distinct ids}; a corpus may be named more than once (union)."""
    out = collections.defaultdict(set)
    for item in items or ():
        if item.count(":") != 1:
            raise ValueError(f"signer spec {item!r}: expected CORPUS:ID[,ID...]")
        corpus, ids = item.split(":")
        values = [v.strip() for v in ids.split(",")]
        if not corpus or not values or any(not v for v in values):
            raise ValueError(f"signer spec {item!r}: expected CORPUS:ID[,ID...]")
        out[corpus].update(values)
    return {c: tuple(sorted(v)) for c, v in sorted(out.items())}


def corpus_name(manifest: Mapping, record: Mapping) -> str:
    return record.get("corpus") or manifest.get("corpus_id") or "unnamed"


def signer_of(record: Mapping) -> str | None:
    """The corpus's own signer id when the record carries one (Sem-Lex ``source.signer_id``), else the pseudonymous
    ``performer_sha256``."""
    source = record.get("source") or {}
    return str(source["signer_id"]) if source.get("signer_id") not in (None, "") else record.get("performer_sha256")


def signer_matches(record: Mapping, ids) -> str | None:
    """The id in ``ids`` that names this record's signer: its own signer id, its performer SHA-256, or a prefix of at
    least 12 hex digits of that SHA-256."""
    own = (record.get("source") or {}).get("signer_id")
    performer = record.get("performer_sha256") or ""
    for i in ids:
        if (own not in (None, "") and str(own) == i) or (performer and (i == performer or
                                                                        (len(i) >= 12 and performer.startswith(i)))):
            return i
    return None


def is_how2sign_test_signer(record: Mapping, name: str | None = None) -> bool:
    corpus = (name or record.get("corpus") or "").lower()
    if "how2sign" not in corpus and "h2s" not in corpus:
        return False
    source = record.get("source") or {}
    return (record.get("signer_component") in HOW2SIGN_TEST_COMPONENTS or record.get("signer_component") is None
            or str(source.get("signer_id")) in HOW2SIGN_TEST_SIGNERS)


def check_loadable(record: Mapping) -> None:
    """Hard guard: raise unless ``record`` may be read (never a test-partition record, never How2Sign signer 9, and no
    How2Sign record whose component is unknown). Not an ``assert``: it holds under ``python -O`` too."""
    original = record.get("source_partition", record.get("partition"))
    if original in FORBIDDEN_PARTITIONS or record.get("partition") in FORBIDDEN_PARTITIONS:
        raise RuntimeError(f"{record.get('sign')}: a {original} record may never be loaded")
    if is_how2sign_test_signer(record):
        raise RuntimeError(f"{record.get('sign')}: How2Sign signer 9 (or an unknown How2Sign component) may never be "
                           "loaded")


def code_labels(primary: Mapping, labels) -> dict[str, set]:
    """ASL-LEX code -> the labels whose primary-manifest records carry it."""
    out = collections.defaultdict(set)
    for r in primary["records"]:
        g = r.get("gloss") or {}
        if g.get("asl_lex_code") not in NO_CODE and g.get("label") in labels:
            out[g["asl_lex_code"]].add(g["label"])
    return out


def signbank_targets(gloss_map: Mapping, labels) -> dict[str, set]:
    """Sign Bank gloss -> the labels it maps to *exactly* (``method == "exact"``), as recogniser v2."""
    out = collections.defaultdict(set)
    for g, m in gloss_map["mapping"].items():
        if m["method"] == "exact" and g in labels:
            for c in m["candidates"]:
                out[c].add(g)
    return out


def label_mapper(mapping: str, labels, *, codes: Mapping | None = None,
                 signbank: Mapping | None = None) -> Callable[[Mapping], str | None]:
    """record -> its label (exactly one) or None."""
    labels = set(labels)

    def one(targets):
        targets = set(targets or ())
        return next(iter(targets)) if len(targets) == 1 else None

    if mapping == "label":
        return lambda r: (r.get("gloss") or {}).get("label") if (r.get("gloss") or {}).get("label") in labels else None
    if mapping == "upper":
        def upper(r):
            label = (r.get("gloss") or {}).get("label")
            return label.upper() if isinstance(label, str) and label.upper() in labels else None
        return upper
    if mapping == "asllex":
        if codes is None:
            raise ValueError("the asllex mapping needs the primary manifest's codes")
        return lambda r: (None if (r.get("gloss") or {}).get("asl_lex_code") in NO_CODE
                          else one(codes.get((r.get("gloss") or {}).get("asl_lex_code"))))
    if mapping == "signbank":
        if signbank is None:
            raise ValueError("the signbank mapping needs the gloss map")
        return lambda r: one(signbank.get((r.get("gloss") or {}).get("label")))
    if mapping == "entry":
        return lambda r: (lambda label: label if label in labels else None)(entry_label_of(r))
    raise ValueError(f"unknown mapping {mapping!r}")


def assemble(corpora, labels, *, holdout: Mapping | None = None, exclude: Mapping | None = None,
             whole_clip: Iterable[str] = ()) -> tuple[list[dict], dict]:
    """(records, summary) for ``corpora``: a list of (manifest, spec, mapper). Each kept record is a copy with its
    label, partition (``train`` / ``val:<c>`` / ``holdout:<c>``), ``source_partition``, ``corpus`` and ``_weight``
    (its corpus weight). ``whole_clip``: corpora whose ``continuous.window_seconds`` trim is removed (the clip as
    stored). Unknown corpora or signer ids in ``holdout`` / ``exclude`` are refused."""
    holdout, exclude, whole_clip = dict(holdout or {}), dict(exclude or {}), set(whole_clip)
    names = []
    for manifest, spec, _ in corpora:
        own = {corpus_name(manifest, r) for r in manifest["records"]} or {manifest.get("corpus_id") or "unnamed"}
        if len(own) != 1:
            raise ValueError(f"{spec.key}: one corpus per manifest (found {sorted(own)})")
        names.append(own.pop())
    every = set(names)
    for what, spec in (("holdout", holdout), ("exclude", exclude), ("whole-clip", {c: () for c in whole_clip})):
        unknown = set(spec) - every
        if unknown:
            raise ValueError(f"--{what}: unknown corpora {sorted(unknown)} (known: {sorted(every)})")
    both = {c: set(holdout.get(c, ())) & set(exclude.get(c, ())) for c in holdout}
    if any(both.values()):
        raise ValueError(f"signers both held out and excluded: {({c: sorted(v) for c, v in both.items() if v})}")
    if len(set(names)) != len(names):
        raise ValueError(f"two corpora share a name: {names}")
    records, used = [], collections.defaultdict(set)
    counts = collections.defaultdict(collections.Counter)
    for (manifest, spec, mapper), name in zip(corpora, names):
        video_drops = video_hygiene(manifest["records"])
        for r in manifest["records"]:
            c = counts[name]
            partition = r.get("partition")
            if partition in FORBIDDEN_PARTITIONS:
                c[f"drop:{partition}_partition"] += 1          # never looked at further
                continue
            if partition not in ("train", "val"):
                c[f"drop:partition_{partition}"] += 1
                continue
            if is_how2sign_test_signer(r, name):
                raise RuntimeError(f"{r.get('sign')}: How2Sign signer 9 is in a recogniser corpus")
            hit = signer_matches(r, exclude.get(name, ()))
            if hit is not None:
                used[(name, "exclude")].add(hit)
                c["drop:excluded_signer"] += 1
                continue
            if r.get("sign") in video_drops:
                c[f"drop:{video_drops[r['sign']]}"] += 1
                continue
            label = mapper(r)
            if label is None:
                c["drop:unmapped_label"] += 1
                continue
            held = signer_matches(r, holdout.get(name, ()))
            if held is not None:
                used[(name, "holdout")].add(held)
            new = "train" if partition == "train" and held is None else (f"holdout:{name}" if held is not None
                                                                         else f"val:{name}")
            continuous = dict(r["continuous"])
            if name in whole_clip:
                continuous.pop("window_seconds", None)
            out = dict(r, corpus=name, partition=new, source_partition=partition, continuous=continuous,
                       gloss=dict(r.get("gloss") or {}, label=label, source_label=(r.get("gloss") or {}).get("label")),
                       _weight=float(spec.weight))
            check_loadable(out)
            records.append(out)
            c[f"keep:{new}"] += 1
    for name, spec in (("holdout", holdout), ("exclude", exclude)):
        for corpus, ids in spec.items():
            missing = set(ids) - used[(corpus, name)]
            if missing:
                raise ValueError(f"--{name} {corpus}: no record of signer(s) {sorted(missing)}")
    val_split = split_validation(records)
    summary = dict(corpora={name: dict(spec.to_dict(), counts=dict(sorted(counts[name].items())))
                            for name, (_, spec, _) in zip(names, corpora)},
                   holdout={c: list(v) for c, v in holdout.items()}, exclude={c: list(v) for c, v in exclude.items()},
                   whole_clip=sorted(whole_clip), val_split=val_split,
                   partitions=dict(sorted(collections.Counter(r["partition"] for r in records).items())))
    return records, summary


def video_hygiene(records) -> dict[str, str]:
    """{sign: reason} of the clips a corpus with source video URLs (WLASL) must not contribute, decided from every
    record's metadata (all partitions; no state is read):
    - ``video_multi_label``: every clip of a video whose clips carry two or more glosses;
    - ``train_video_in_test_or_val``: a training clip whose video also gives a test or validation clip;
    - ``gloss_with_variants``: every clip of a gloss recorded with more than one ``variation_id`` (the upper-case
      spelling cannot tell the variants apart).
    Corpora without ``source.url`` / ``gloss.variation_id`` are untouched."""
    by_url = collections.defaultdict(list)
    variants = collections.defaultdict(set)
    for r in records:
        url = (r.get("source") or {}).get("url")
        if url:
            by_url[url].append(r)
        g = r.get("gloss") or {}
        if "variation_id" in g:
            variants[g.get("label")].add(g["variation_id"])
    drops = {}
    multi_variant = {label for label, v in variants.items() if len(v) > 1}
    for r in records:
        if (r.get("gloss") or {}).get("label") in multi_variant:
            drops[r["sign"]] = "gloss_with_variants"
    for url, rs in by_url.items():
        if len({(r.get("gloss") or {}).get("label") for r in rs}) > 1:
            for r in rs:
                drops.setdefault(r["sign"], "video_multi_label")
        elif any(r.get("partition") in ("test", "val") for r in rs):
            for r in rs:
                if r.get("partition") == "train":
                    drops.setdefault(r["sign"], "train_video_in_test_or_val")
    return drops


def _half_of(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 2


def split_validation(records: list[dict]) -> dict:
    """Split every ``val:<corpus>`` partition, in place, into ``select:<corpus>`` (checkpoint selection) and
    ``gate:<corpus>`` (the instrument gates), so no gate reads the clips the checkpoint was chosen on. Signer-disjoint
    when the corpus's validation has two or more signers: signers in the order of SHA-256("<corpus>\\n<signer>"),
    each given to the half with fewer clips so far (ties: select). With one validation signer (ASLLVD, RIT) the clips
    are split by SHA-256("<corpus>\\n<sign>") parity, which is clip-disjoint only (recorded). Returns the split."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in records:
        if r["partition"].startswith("val:"):
            by[r["partition"][4:]][signer_of(r) or "unknown"].append(r)
    out = {}
    for corpus, signers in sorted(by.items()):
        halves = {"select": [], "gate": []}
        if len(signers) >= 2:
            order = sorted(signers, key=lambda s: hashlib.sha256(f"{corpus}\n{s}".encode()).hexdigest())
            clips = {"select": 0, "gate": 0}
            for s in order:
                half = "select" if clips["select"] <= clips["gate"] else "gate"
                halves[half].append(s)
                clips[half] += len(signers[s])
                for r in signers[s]:
                    r["partition"] = f"{half}:{corpus}"
            mode = "signer-disjoint"
        else:
            for rs in signers.values():
                for r in rs:
                    half = "select" if _half_of(f"{corpus}\n{r['sign']}") == 0 else "gate"
                    r["partition"] = f"{half}:{corpus}"
            halves = {h: sorted(signers) for h in halves}
            mode = "clip-disjoint (one validation signer)"
        out[corpus] = dict(mode=mode, **{h: dict(signers=[str(s)[:16] for s in sorted(halves[h], key=str)],
                                                 clips=sum(r["partition"] == f"{h}:{corpus}" for rs in signers.values()
                                                           for r in rs)) for h in halves})
    return out


def load_digest(record: Mapping) -> str:
    """SHA-256 naming exactly what ``corpus_manifest.load_sample`` reads for this record: the state, the usable
    channels, the trim window and the mirror flag. A decoded copy is used only for the record it was made from."""
    from ..data_engineering.corpus_manifest import usable_channels
    part = record["continuous"]
    spec = dict(state_sha256=part["state_sha256"], usable=list(usable_channels(record, "continuous")),
                window_seconds=part.get("window_seconds"), mirror=record.get("mirror") is True)
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def recon_lookup(index: Mapping) -> dict[tuple[str, str], dict]:
    """(corpus, sign) -> index entry for every decoded state of a ``build_recon_states.py`` index."""
    out = {}
    for e in index["entries"]:
        if e.get("status") not in ("converted", "already_present"):
            continue
        k = (e["corpus"], e["sign"])
        if k in out and out[k]["recon_sha256"] != e["recon_sha256"]:
            raise ValueError(f"{k}: two decoded states in the index")
        out[k] = e
    return out


def attach_recon(records: list[dict], lookup: Mapping) -> collections.Counter:
    """Give each record whose decoded copy matches its load digest a ``_recon`` (key, SHA-256); counts per partition."""
    counts = collections.Counter()
    for r in records:
        e = lookup.get((r["corpus"], r["sign"]))
        ok = e is not None and e["load_digest"] == load_digest(r)
        if ok:
            r["_recon"] = dict(state_key=e["recon_key"], state_sha256=e["recon_sha256"])
        counts[f"{r['partition']}:{'with' if ok else 'without'}"] += 1
    return counts


def data_digest(payload: Mapping) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


__all__ = ["CorpusSpec", "MAPPINGS", "FORBIDDEN_PARTITIONS", "RELEASABLE_CORPORA", "RELEASE_LABELLED_CORPORA",
           "RELEASE_CLEAN_TOKENIZERS", "RELEASE_CLEAN_TOKENIZER_SHA256", "filter_corpus", "entry_label_of", "entry_labels", "release_check",
           "parse_corpus_spec", "parse_signer_specs", "corpus_name",
           "signer_of", "signer_matches", "is_how2sign_test_signer", "check_loadable", "code_labels",
           "signbank_targets", "label_mapper", "assemble", "load_digest", "recon_lookup", "attach_recon", "data_digest"]
