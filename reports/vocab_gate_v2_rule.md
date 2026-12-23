# Vocabulary gate v2: rule for the G1 measurement of MUST and CAN

**DRAFT, not declared** (written 2026-12-23 08:16 UTC). Prepared, not launched. Declaring it needs a review; launching it needs the declaration.

Code: `scripts/vocab_gate_v2.py`, `runpod/fleet/vocab_gate_v2.sh`, tests `tests/test_vocab_gate_v2.py`. It is a GPU measurement, not a decision read: no back-translator, no sentence, no composed read.

## 1. Why

The modality mapping (`vocabulary_expansion.expanded_selection(..., modality=True)`) signs a modal span only with a label in the gate's G1 targets (`fix_targets`). MUST (obligation) and CAN (ability, permission, "be able to") are official r10 entries. Neither has a G1 record in v1's `round20/vocab-gate/gate.json` (SHA-256 `cbbde609…`): neither was in v1's lists, and neither has a stored A5 R5. So under the RC0 candidate's gate restriction those mappings stay blocked.

## 2. Entries (stated; nothing else is measured or judged)

| Entry | In | Why |
|---|---|---|
| `must` | yes | r10 entry; recogniser label `MUST`; no v1 G1 record |
| `can` | yes | r10 entry; no v1 G1 record. **v1's label rule gives it no label** (the recognisers hold `CAN1` and `CAN2`, not `CAN`; `round20_lib.entry_label`). Under v1's G1, an unlabelled target fails ("a missing measurement fails"). So CAN fails G1 by construction unless a separate, declared label amendment comes first. This rule makes no such amendment. |
| `cannot`, `future`, `maybe`, `should`, `not` | no | v1's gate.json already holds a G1 record for each (checked by name only; no score was read). The job refuses to run if that stops being true. |

The job refuses any entry outside `{must, can}`. `--entries` may name a subset (for example `must` alone), never another entry.

## 3. Measurement and thresholds: v1's, unchanged

- **Samples.** `vocab_gate.run` itself, called through `vocab_gate.main`, uses:
  - the same recipe (`vocab_gate.RECIPE`: W14b step 30000, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, decoder gains on);
  - draw `vocab_gate.GATE_DRAW` = 200, with seeds `rerank_seeds(draw_seed(e, 200), 16)`;
  - 16 samples, each read by v3d and v2.
- **Draw 200 is fresh for both entries**, because neither was in v1's lists.
- **Check.** Each entry is a free-fix target judged by `vocab_gate.target_g1` under `vocabulary_expansion.GATE`, as v1 judged its targets: G1 is v3d R5 over 16 labelled samples ≥ `GATE["v3d_r5"]` (0.5). There is no stored A5 value for either entry.
- **No new threshold.** The v2 code defines none. It imports `GATE` and `target_g1` and refuses to run if v1's stored `rule` is not `GATE`.
- **The measurement code is v1's.** v1 ran from bundle commit `8ca5a78`. Between that commit and this one, none of these files changed: `vocab_gate.py`, `round20_word_cache.py`, `round20_lib.py`, `rerank.py`, `vocabulary_expansion.py`, `validate_sign_recognizer.py`, `evaluate_text_to_motion.py`, `exposure_diagnostic.py`, `compositional.py`, `canonical_skeleton.py`, `tok_probes.py`, `train_text_to_motion.py`.
- **No anchors.** G1 needs none, so no incumbents are measured. There are no candidates and no letters.

## 4. Output: write-once, a new prefix

- **Where.** `round20/vocab-gate-v2/`: `runs/<run>/inputs/lists.json`, `runs/<run>/shards/run-shard-0.json`, then `gate.json` last. A smoke goes under `smoke/<run>/`, a failure under `partial/<run>/`, and logs under `logs/`.
- **v1 untouched.** The v2 store writes only under `round20/vocab-gate-v2/`. It reads only:
  - v1's gate.json (pinned) and v1's void folder;
  - the eight A5 caches' index files;
  - its own prefix.
- **Write-once.**
  - The preflight refuses if v2's gate.json stands, if a void marker stands, or if a stray key exists.
  - Every upload refuses a key that already exists.
  - v2 runs once. A rerun needs a new rule and a new prefix.
- **gate.json (v2)** holds:
  - `targets`: the G1 record of each stated entry;
  - `fix_targets` and its hash: the entries that pass;
  - `admitted` = {} (v2 admits no new non-r10 entry);
  - `extends`: v1's key and SHA-256;
  - the rule, the draw, the recipe, and the code digests.

## 5. Outcome only extends

- **Union.** A future candidate (candidate_v2; `configs/rc0/candidate_v1.json` is not changed) reads `vocab_gate_v2.union_gates(v1, v2)`:
  - `fix_targets` = v1's fix targets ∪ v2's passing entries;
  - `admitted` = v1's admitted entries, unchanged (same hash);
  - both gates are pinned by SHA-256.
- **Never removes.** No v1 entry is removed or re-judged. The union refuses a v2 that names any entry with a v1 G1 record, a v2 entry outside the stated list, or a v2 that admits anything.
- **If an entry fails G1**, it stays blocked, exactly as now.
- **This rule is not the candidate's read.** Whether a candidate using the union is better is decided by that candidate's own declared read, not here.

## 6. Cost

- **Work.** One NVIDIA L40S at $1.09/h; 2 entries × 16 samples on one process, plus a 4-sample smoke.
- **Estimate.** v1 took 3.7 h for 963 entries on 4 processes, about 55 s per entry per process. The sampling here is minutes; the time is pod setup and two model loads.
  - **Estimated:** about 0.5 h, about $0.55.
  - **Budget stop:** 1 h (`BUDGET_SECONDS`), $1.09.
  - **Worst case**, with timeouts: about 1.5 h, $1.65.
