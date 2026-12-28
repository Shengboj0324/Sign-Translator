# RC0 candidate v5: draft text for the model card and README (NOT applied)

Status: **draft, waiting for the L-confirm verdict.** Nothing here is in `docs/MODEL_CARD.md` or `docs/RC0_README_DRAFT.md` yet.
Apply it only if the stored L-confirm verdict (`round20/lexical-miss-confirm/verdict.json`) is adopted **and** superior and its
SHA-256 has been pinned as `LC_VERDICT_SHA256` in `scripts/rc_translate.py`. If the verdict is adopted but not superior, or not
adopted, candidate v5 stays off, RC0 stays candidate v4, and only the "Lever L" results row below is added, with the verdict's
outcome.

Placeholders, each filled from the stored verdict (never rounded differently from the verdict file):

| Placeholder | Verdict field |
|---|---|
| `{{LC_SHA}}` | SHA-256 of the stored verdict (first 8 hex in text, full in `LC_VERDICT_SHA256`) |
| `{{DATE}}` | the verdict's stored time (UTC) |
| `{{MARGIN}}`, `{{MARGIN_LB}}` | `primary.likelihood_margin.difference` and its adjusted lower bound |
| `{{BLEU}}`, `{{BLEU_LB}}` | `primary.bleu` difference and lower bound |
| `{{SPECIFIC}}`, `{{SPECIFIC_LB}}` | `primary.sentence_specific` difference and lower bound |
| `{{SPOT}}` | `primary.spotting` difference |
| `{{CHANGED_MARGIN}}`, `{{CHANGED_N}}` | `primary.changed_subset` margin difference and its sentence count |
| `{{RECALL_BASE}}`, `{{RECALL_ARM}}` | report-only content-word recall, R+P and R+P+L |
| `{{WRIST_P}}`, `{{WRIST_L}}`, `{{WRIST_R}}` | `primary.wrist_guard.readings.raw.{pooled,left,right}`: base → arm, and the bound against delta |
| `{{LEDGER_P}}`, `{{LEDGER_L}}`, `{{LEDGER_R}}` | cumulative drift after L (`rc0_candidate_v5_check.py ledger` → `reports/wrist_drift_ledger_v5.json`) |

## 1. Model card, summary table: replace the "What ships as RC0" row

| What ships as RC0 | Candidate v5 (`configs/rc0/candidate_v5.json`, the default `--config rc0`): candidate v4, every field unchanged, plus lever L for vocabulary misses (an English word the vocabulary lacks is signed by its lemma, e.g. *said* as SAY, or by a curated concept mapping, e.g. *conference* as MEETING). The official configuration, every pin unchanged, plus the finger filter, the timed vocabulary fixes, the timing floor and cap, the modality mapping with its CANNOT fallback, lever L and the meaning guard. No face or head layer, no clock-time mapping, no fingerspelled names. Until {{DATE}} RC0 was candidate v4, the same without lever L |

## 2. Model card, summary table: new row after "Meaning pack"

| Lever L for vocabulary misses (on top of candidate v4) | **Adopted: non-inferior and better.** First read (2,400 fresh OpenASL captions): every guard passed except W5's wrist floor, so not adopted. Confirmation read (2,216 more fresh captions × 32 word draws, W5's floor replaced project-wide by a side-dependent wrist non-inferiority guard derived from earlier reads only): likelihood margin over blank **{{MARGIN}}** (95% lower bound {{MARGIN_LB}}), BLEU {{BLEU}} (lower bound {{BLEU_LB}}), sentence-specific margin {{SPECIFIC}} (lower bound {{SPECIFIC_LB}}), word spotting {{SPOT}}; on the {{CHANGED_N}} captions L changes, margin {{CHANGED_MARGIN}}; raw wrist speed pooled {{WRIST_P}}, left {{WRIST_L}}, right {{WRIST_R}} (guard passed). Content words signed (report only): {{RECALL_BASE}} → {{RECALL_ARM}}. Automatic readers only |

## 3. Model card, section 2 (what the system does): new item 9

9. **RC0: candidate v5** (`--config rc0`, the default, also `--config rc0-candidate-v5`; `configs/rc0/candidate_v5.json`;
   section 8): candidate v4, every other field unchanged, with **L, lever L for vocabulary misses**, in the word plan
   (`signtranslator/generation/lexical_miss.py`). After candidate v4 has planned a sentence, a single content word the
   vocabulary does not hold is mapped to an existing sign:
   - **irregular inflections** from a fixed, committed table (*said* → SAY, *made* → MAKE, *thought* → THINK, *told* → TELL);
   - **concept mappings** from a curated table (concept map v2.1, 934 English words, each justified against an ASL-LEX or
     ASL Signbank gloss and its English translation, never chosen from a reader's output), e.g. *conference* → MEETING,
     *information* → INFORM;
   - **never** for a name (capitalised, a detected proper noun or a known name), a fixed phrase, a passive *done*, a modal,
     an ambiguous form (*left*, *leaves*, *lives*, …) or a stop word.
   The plan is the lexical-miss read's decision arm R+P+L, computed by that read's own code (`lexical_miss_read.selection`,
   its `timing_record` at the floor and cap, the meaning pack read's `compose_at`). Over the L-confirm read's 2,216 stored
   sentences the entry point gives the words and frames the read recorded for every one (944 of them changed by L;
   `reports/rc0_candidate_v5_golden_verify.json`). L changes none of the 18 demo sentences; on sentences written to show it,
   "He said they made dinner." becomes SAY MAKE DINNER (candidate v4: DINNER) and "She told me about the conference." SHE
   TELL ABOUT MEETING (candidate v4: SHE ABOUT; `reports/rc0_candidate_v5_demo_golden.json`). It runs only when **four**
   stored verdicts pinned in the code switch it on: candidate v4's three and the L-confirm read's, which must be adopted
   **and** better than candidate v4. If the L-confirm check fails, `--config rc0` runs candidate v4; then candidate v3, v2
   and the official form as before. Each fallback is printed, named on the output line (`form: rc0-candidate-v4 (FALLBACK:
   <reason>)`) and recorded.

   Known limits: the reader is scored against English, so a mapped sign (MEETING for *conference*) gets less credit than it
   may deserve; the vocabulary's clip for a mapped gloss may be a different variant from the lexical source's sign; the
   concept map uses ASL-LEX (CC BY-NC) and ASL Signbank glosses (their own terms), recorded in
   `reports/release_licence_audit.md`.

## 4. Model card, section 8 (configuration): after the candidate v4 paragraphs

**RC0: candidate v5** (`configs/rc0/candidate_v5.json`; `--config rc0`, the default of `translate`, and
`--config rc0-candidate-v5`) is candidate v4 with one more component; the code refuses it if any other field differs from the
pinned candidate v4 file. Its own canonical SHA-256 is pinned too (`CANDIDATE_V5_CONFIG_SHA256`, `36b40096…`).

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `lexical_miss` (L: the irregular table and concept map v2.1, any official entry; the read's form R+P+L) | The function (`lexical_miss.map_misses`) and module, the form R+P+L with targets "any", base timing T*; the concept map (file, `15e91012…`, tag v2.1) and the irregular table's hash (`e2b4ebb8…`); candidate v4 by name and canonical hash (`26539f4c…`); the L-confirm read's stored plan (`8ef5c296…`); its verdict (key, kind, rule `02ea51ed…`, decision R+P+L against R+P; its SHA-256 is pinned in the code only, `{{LC_SHA}}`); the first lexical-miss read's verdict (`ae79cc64…`, rule `e8e5545a…`, not adopted), cited | Load: everything the code pins. Bundle build: the concept map and irregular table here must be the frozen ones. Every sentence: the word plan is the read's own selection of R+P+L; its frames the read's own timing code and checks at T*, with the base R+P checked equal to candidate v4's form; the composed state must equal the read's own composition bit for bit and every plan core must be at least its floor, or nothing is written |

**Its switch.** Candidate v5 runs only if **all four** verdicts switch it on: candidate v4's switch, exactly as above, and the
stored L-confirm verdict, read from R2 only, with the SHA-256 pinned in the code (`LC_VERDICT_SHA256`, `{{LC_SHA}}`), the
declared rule's (`02ea51ed…`), read by the pinned code (digest `3182cf73…`), not void, `adopted` true **and superior**
(`primary.superior` and `headline.superiority_claimed`), decision "R+P+L against R+P", an outcome that opens "R+P+L passes the
confirmation", read on candidate v4 at T* under the pinned timing floor and cap and meaning pack verdicts, under the plan pinned
in the code, whose base, finger filter, gates, RC0, selection, frozen lever, timing constants and "no NMM" are the
configuration's; the first lexical-miss read's verdict must be stored with its pinned bytes; no void marker may stand under the
read's `void/`. Only identity, void, adoption, superiority, outcome and plan fields are read, never a score. The code that makes
R+P+L's words and frames must be byte for byte the code the read ran (`configs/rc0/candidate_v5_code_pins.json`, pinned by SHA-256
in the code: 184 files, the plan path's import closure plus the concept map, each hashed at the read's declaring commit `c5bf8d6`;
candidate v4's 177 files are among them, with the same bytes). An edited or broken file switches candidate v5 off and `rc0`
falls back to candidate v4, visibly. **The fallback chain:** L-confirm check fails → candidate v4; candidate v4's fails too →
candidate v3; then candidate v2; then the official configuration with the meaning guard.

## 5. Model card, section 5 (results): wrist drift ledger, new row

| Lever | Verdict | Change (raw pooled / left / right) | Cumulative | Guard |
|---|---|---|---|---|
| L (lexical misses: irregular table, concept map v2.1) | `{{LC_SHA}}` | {{WRIST_P}} / {{WRIST_L}} / {{WRIST_R}} | {{LEDGER_P}} / {{LEDGER_L}} / {{LEDGER_R}} | side-dependent non-inferiority: passed; W5's floor: report only |

The ledger stays report only; the release bar (every wrist reading inside the real-signer span) is {{MET_OR_NOT}}.

## 6. README draft (`docs/RC0_README_DRAFT.md`, "Configuration"): replace the first paragraph

The default is RC0, `configs/rc0/candidate_v5.json` (`--config rc0`, also `--config rc0-candidate-v5`): the official
form, every pin unchanged, plus the finger filter, the timed vocabulary fixes, the timing floor and cap, the modality
mapping with its CANNOT fallback, lever L for vocabulary misses (irregular inflections and a curated concept map) and the
meaning guard. It switches on only with the four verdicts pinned in the code, the timed vocabulary read's, the timing floor
and cap read's, the meaning pack read's and the L-confirm read's, read from the project's store on every run; otherwise it
falls back, visibly, to `configs/rc0/candidate_v4.json` (`--config rc0-candidate-v4`: the same without lever L, RC0 until
{{DATE}}), to `configs/rc0/candidate_v3.json`, to `configs/rc0/candidate_v2.json` or to the official form with the meaning
guard.

## 7. If the verdict does not switch v5 on

Add only the results row (section 2 above) with the verdict's outcome in place of "Adopted: non-inferior and better", e.g.
"**Not adopted.** … the base stays RC0 candidate v4", or "**Adopted, non-inferior only (not better): not switched on.** RC0's
switch for candidate v5 requires a better result", and leave `LC_VERDICT_SHA256` None. Candidate v5 stays in the repository,
refused, as the record of the prepared form.
