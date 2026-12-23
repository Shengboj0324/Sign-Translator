# Vocabulary gate v2: rule for the G1 measurement of MUST

**Declared 2026-12-23 10:07 UTC** by the coordinator after two independent reviews (8891ade: go with fixes; c8ce41f: go) and before any v2 measurement. The job's `V2_DECLARED` names this declaring commit, set in a later commit; without it a full run refuses. (Written 2026-12-23 08:16 UTC; review fixes applied the same day.)

Code: `scripts/vocab_gate_v2.py`, `runpod/fleet/vocab_gate_v2.sh`, tests `tests/test_vocab_gate_v2.py`. It is a GPU measurement, not a decision read: no back-translator, no sentence, no composed read.

## 1. Why

The modality mapping (`vocabulary_expansion.expanded_selection(..., modality=True)`) signs a modal span only with a label in the gate's G1 targets (`fix_targets`). MUST (obligation) and CAN (ability, permission, "be able to") are official r10 entries. Neither has a G1 record in v1's `round20/vocab-gate/gate.json` (SHA-256 `cbbde609…`): neither was in v1's lists, and neither has a stored A5 R5. So under the RC0 candidate's gate restriction those mappings stay blocked. This run measures MUST only (section 2).

## 2. Entries (stated; nothing else is measured or judged)

**The entry list for this run is {MUST}.**

| Entry | In | Why |
|---|---|---|
| `must` | yes | It is an r10 entry with the recogniser label `MUST`. v1 has no G1 record for it. It appears in none of v1's four lists (`lists.json`, SHA-256 `29b46035…`, the file v1's gate.json was judged on), so its draw-200 samples are fresh. |
| `can` | no | **It has no recogniser label under v1's label rule.** The recognisers hold `CAN1` and `CAN2`, not `CAN` (`round20_lib.entry_label`). Under v1's G1 an unlabelled target fails ("a missing measurement fails"), so measuring it would only confirm a failure fixed in advance. A label amendment (CAN → CAN1 or CAN2) would change G0's label rule, and needs its own declared rule. This rule makes none. |
| `cannot`, `future`, `maybe`, `should`, `not` | no | v1's gate.json already holds a G1 record for each (checked by name only; no score was read). The job refuses to run if that stops being true. |

The job refuses any entry outside `{must}`. It takes its entries only from `ENTRIES`, which has no default and is logged.

## 3. Measurement and thresholds: v1's, unchanged

- **Samples.** `vocab_gate.run` itself, called through `vocab_gate.main`, uses:
  - the same recipe (`vocab_gate.RECIPE`: W14b step 30000, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, decoder gains on);
  - draw `vocab_gate.GATE_DRAW` = 200, with seeds `rerank_seeds(draw_seed(e, 200), 16)`;
  - 16 samples, each read by v3d and v2.
- **Draw 200 is fresh for MUST**, because it is in none of v1's lists (checked against the pinned v1 `lists.json`).
- **Check.** Each entry is a free-fix target judged by `vocab_gate.target_g1` under `vocabulary_expansion.GATE`, as v1 judged its targets: G1 is v3d R5 over 16 labelled samples ≥ `GATE["v3d_r5"]` (0.5). There is no stored A5 value for MUST.
- **No new threshold.** The v2 code defines none. It imports `GATE` and `target_g1` and refuses to run if v1's stored `rule` is not `GATE`.
- **The measurement code is v1's.** v1 ran from bundle commit `8ca5a78`.
  - Unchanged between that commit and this one: `vocab_gate.py`, `round20_word_cache.py`, `round20_lib.py`, `rerank.py`, `validate_sign_recognizer.py`, `evaluate_text_to_motion.py`, `exposure_diagnostic.py`, `compositional.py`, `canonical_skeleton.py`, `tok_probes.py`, `train_text_to_motion.py`.
  - Changed: `vocabulary_expansion.py`, by the modality merge (`eec7c9f`). That merge added `map_modality` and the `modality` option, which is off by default. `GATE`, `r5` and the `gate_*` functions are unchanged, and the gate job calls none of the new code.
- **No anchors.** G1 needs none, so no incumbents are measured. There are no candidates and no letters.

## 4. Output: write-once, a new prefix

- **Where.** `round20/vocab-gate-v2/`: `runs/<run>/inputs/lists.json`, `runs/<run>/shards/run-shard-0.json`, then `gate.json` last. A smoke goes under `smoke/<run>/`, a failure under `partial/<run>/`, and logs under `logs/`.
- **v1 untouched.** The v2 store writes only under `round20/vocab-gate-v2/`. It reads only:
  - v1's gate.json (pinned) and v1's void folder;
  - the eight A5 caches' index files;
  - its own prefix.
- **Declared.** A full run needs the declaring commit (`V2_DECLARED`, recorded in gate.json as `declared`) and this file stamped declared.
- **Runs once, write-once.**
  - The preflight refuses if v2's gate.json stands, if any key stands under `runs/` or `partial/<run>/full/` (a full run already started), if a void marker stands, or if a stray key exists.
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
- **Spelling stays v1's.** v1's `spelling_allowed`, `letters_passing`, `names` and `names_sha256` pass through unchanged. v2 decides no spelling.
- **Never removes.** No v1 entry is removed or re-judged. The union refuses a v2 that names any entry with a v1 G1 record, a v2 entry outside the stated list, or a v2 that admits anything.
- **If an entry fails G1**, it stays blocked, exactly as now.
- **This rule is not the candidate's read.** Whether a candidate using the union is better is decided by that candidate's own declared read, not here.

## 6. Cost

- **Work.** One NVIDIA L40S at $1.09/h; 1 entry × 16 samples on one process, plus a 4-sample smoke.
- **Estimate.** v1 took 3.7 h for 963 entries on 4 processes, about 55 s per entry per process. The sampling here is minutes; the time is pod setup and two model loads.
  - **Estimated:** about 0.5 h, about $0.55.
  - **Budget stop:** 1 h (`BUDGET_SECONDS`), $1.09.
  - **Worst case**, with timeouts: about 1.5 h, $1.65.
