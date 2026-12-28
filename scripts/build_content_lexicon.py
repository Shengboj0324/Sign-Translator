"""Build the committed content-word lexicon (``signtranslator/eval/content_lexicon.json``) used by ``signtranslator.eval.content_words``.

Runs once, outside the project's environment, with any Python that has NLTK and its WordNet 3.0 data (the project does not depend on
NLTK; the lexicon is committed so every later run needs nothing but the file):

    /usr/bin/python3 scripts/build_content_lexicon.py --tokens TOKENS.txt --output-file signtranslator/eval/content_lexicon.json

``TOKENS.txt``: one lower-case token per line (``scripts/evaluator_diagnostics.py tokens``). For each token WordNet holds, in any part of
speech (``morphy``): [the part of speech whose lemma carries the most tagged-corpus counts (ties: noun, verb, adjective, adverb), that
lemma, every other candidate lemma in any part of speech]. Tokens WordNet does not hold are left out (``content_words`` calls them "other").
"""
from __future__ import annotations

import argparse
import json

ORDER = ("n", "v", "a", "r")


def entry(token: str, wn) -> list | None:
    best, lemmas = None, []
    for pos in ORDER:
        lemma = wn.morphy(token, pos)
        if lemma is None:
            continue
        lemmas += [lemma] + list(wn._morphy(token, pos))          # every candidate lemma ("saw": saw and see)
        count = sum(l.count() for s in wn.synsets(lemma, pos) for l in s.lemmas() if l.name().lower() == lemma)
        if best is None or count > best[0]:
            best = (count, pos, lemma)
    if best is None:
        return None
    return [best[1], best[2], sorted(set(lemmas) - {best[2]})]


def main(argv=None) -> int:
    from nltk.corpus import wordnet as wn
    import nltk
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", required=True)
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    tokens = sorted({t.strip() for t in open(args.tokens) if t.strip()})
    words = {}
    for t in tokens:
        if not any(c.isalpha() for c in t) or "'" in t:
            continue
        e = entry(t, wn)
        if e is not None:
            words[t] = e
    out = dict(version=1, source=f"WordNet {wn.get_version()} via NLTK {nltk.__version__}: most frequent part of speech by lemma counts",
               tokens_offered=len(tokens), words=words)
    with open(args.output_file, "w") as f:
        json.dump(out, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(dict(offered=len(tokens), held=len(words))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
