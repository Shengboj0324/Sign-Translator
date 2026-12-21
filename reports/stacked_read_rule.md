# Stacked candidate read: rule for the RC0 headline read

**Status: DRAFT, not yet declared.** Revised after the independent review of 52b334a (no-go; fixes B1–B4 applied). Written 2026-12-21 (UTC), before W5's verdict, before W2(b)'s read, before the levers-2-and-3 re-read and before the vocabulary gate job; none of their outcomes exists. It is declared only after an independent review, by replacing this status line with a declaration line and its UTC time. The job (`runpod/fleet/stacked_read.sh`) refuses a declared read until `STK_DECLARED` is this file's SHA-256 and the status line is replaced (`tok_rt_read.check_declared`).

Eval only: nothing trains. The only generation is the read's own word caches, made with the official recipe. Code: `scripts/stacked_read.py`, the job above, `scripts/vocab_gate.py` and `runpod/fleet/vocab_gate.sh` (the gate job, section 7), and `round20_word_cache.py --entries-file`.

**The question.** On sentences no instrument has read, does the base form plus every lever that passed its own declared read keep instrument v1's likelihood margin over blank at predicted timing, and by how much does it move it? The answer is the RC0 headline.

## 1. Base

Fixed now, mechanically from W5's stored verdict (`w2b_finger_read.base_arm`, the function W2(b)'s rule uses):

- W5's verdict adopts a variant (V1, V2 or V3): the base is that variant, with its own options.
- W5's verdict adopts none, or is void: the base is the official form, `--core-margin 0.1`.
- No W5 verdict is stored, or it does not name W5's declared commit `49ce09bc…`: nothing is read.

## 2. Levers: each included only by its own stored verdict

Every lever below enters the stacked form only if its own declared read passed. Each inclusion is read mechanically from a stored object (`stacked_read.levers_of`). **A missing verdict refuses the plan**, so no lever is dropped by reading early.

| Lever | Stored verdict | Included when | Otherwise |
|---|---|---|---|
| **F**, finger filter | `round20/w2b-fingers/verdict.json`, W2(b)'s declared rule (SHA-256 `f83f419c…`), read on this base | it adopts E (5 Hz, 4th order) or W (1.9 Hz, 1st order): that filter | it adopts none, or is void: no F |
| **C**, draw consensus | `round20/levers23-w5/verdict.json`, the levers-2-and-3 re-read declared at plan commit `9135931` (2026-12-20 19:24 UTC), decided on this base | `lever2.outcome` is `candidate` (its 97.5% lower bound above +0.010 nats, with its BLEU and spotting guards) | `closed`, `unresolved`, or void: no C |
| **V**, vocabulary | `round20/vocab-gate/gate.json` (section 7) | it stands and is not void: free fixes on the gate's G1 targets, the gate-admitted entries, names spelled only if the letter check allows spelling (only passing letters) | void: no V |

- A verdict whose base differs from section 1's base refuses the plan (W2(b) and the consensus re-read both decide on W5's adopted arm, so they agree by construction).
- **Interface for the consensus re-read.** That re-read is a local script not yet built. This rule reads from it exactly:
  - `kind` `levers23-w5-verdict`;
  - `declared`: the full declared plan commit, `913593177629f5adc04aca2781d4e3c1fec466de`;
  - `code_digest`: the SHA-256 code digest of the code that wrote it;
  - `decision_arm` (the arm it decided on), `void`, and `lever2.outcome` in {candidate, closed, unresolved}.

  A verdict without any of these, or with another declared commit, refuses the plan.
- **That script needs its own independent review before it runs**, as every declared read's code does. Its verdict is read only if the review is recorded in the plan before the script is run.
- **V's parts go together.** V is one lever. Free fixes always come with a stored, non-void gate; gated words are whatever the gate admitted (possibly none); spelling is on only if `spelling_allowed`. No V part is chosen after any read.

**Stacked form** = base + every included lever. F filters the composed @predicted state's fingers. V changes only the selection: every official word is kept, in order. C is applied last: per sentence, among a group's 8 draws of the composed form, the draw nearest the other seven.

If no lever is included, nothing is compared. The read then gives the base's margin over blank on the fresh sentences as the headline, labelled "no lever passed its own read".

## 3. Sentences: fresh, never read by any instrument

**D20 is not used.** D20 informed the vocabulary's n't → not fix (A5's +0.090) and every lever's local evidence.

**Eligibility of the candidates named in the brief, checked on R2 metadata only (no instrument output opened):**

- **How2Sign val holds no eligible row.** The val pool (c01, c03, c05) is 3,096 rows. `round20/d20.json`'s own counts account for all of them:

  | Rows | Count | Why not eligible |
  |---|---:|---|
  | D20 (rater draw included) | 500 | D20, and the rater draw |
  | C20 | 1,000 | C20 |
  | The reserve | 562 | the reserve |
  | The 1,000 (`validation_sentences(mix, 1000)`) | 1,000 | read by v1 in Phase B (10-31: W14b composition, best of 16 gains and no gains, end-to-end, real, blank, mismatched) and by instrument v2's first gates |
  | The 300 outside the 1,000 | 11 | the pilot's 300, read by v1 |
  | Rows sharing a text with the 1,000 | 18 | their text was read with the 1,000 |
  | Rows sharing a text with D20 | 5 | their text is D20's |

  v1's fine-tuning lists also hold 234 of D20's clips and 455 of C20's, so How2Sign val is not fresh to v1 in any case.
- **How2Sign test and `heldout_official`** (3,111 rows) are test partitions, and c00 is excluded.
- **How2Sign train** trained v1, its parent and the generator, and is the spelling lexicon's own corpus.
- **YouTube-ASL monitor** (536) and **How2Sign c04** (344) were instrument v2's selection sets.

**The fresh draw declared here: FLORES-200 dev English, the 2M-Flores-ASL `dev` metadata, sentences no instrument has read.**

- **The source:** `acquisition/2026-10-30-v1/2m-flores-asl/files/data/dev/metadata.csv`, sha256 `6974542d…` (999 rows; CC BY-SA 4.0, as acquired).
- **Excluded, mechanically** (`stacked_read.eligible_sentences`):
  - a repeated normalised text (2 rows);
  - every text of a clip in the cross-domain manifest that instrument v2's G4 gate read (`2m-flores-asl-v1/manifest.json`, `cd78068d…`; 638 dev rows). G4 read 1,253 clips (real, blank, mismatched); the other clips were filtered out of that manifest for lasting over 20 s, so their sentences were never read;
  - every text equal to any How2Sign record's text in r10 (every partition): none.
- **Not used at all:** FLORES devtest (a test split by its own name), which stays unread.
- **The set: all 359 eligible sentences**, in FLORES id order. `round20/stacked-read/inputs/fresh-set.json`, sha256 `ffc1449c139b01f176669b791df353e81302ad9a86c601e2145c151d92c8a6c2`. Each pod rebuilds it from the pinned inputs and refuses any byte difference.

**How fresh it is, and how far that goes.**
- **No instrument has read these sentences**, and no lever's evidence came from them.
- **None of the project's own training sets holds them:** r10 and r14b hold no FLORES record, and v2's trainer refuses it.
- **Pretrained components may have seen this kind of text.** v1's T5 text side and the prior's byte-level text encoder start from pretrained weights or general web text, and Wikinews, Wikivoyage and Wikibooks are common in such corpora. FLORES itself may be in them. So the sentences are not guaranteed unseen by every model.
- **Why that does not bias the comparison:** the read is paired. Base and stacked forms are read by the same v1 on the same sentence, and any familiarity with the reference text enters both sides. It can still move the absolute margins that the headline also reports.

**What it costs in comparability (known limits, stated before any read):**
- **Out of How2Sign's domain:** Wikinews, Wikivoyage and Wikibooks prose, 25.5 tokens per sentence against D20's 19.4.
- **Lower coverage:** 47.6% of content tokens under r10, against D20's 57.7%; 9.7 official words per sentence; free fixes touch only 23 sentences (6.4%).
- **Margins are expected smaller and noisier than on D20.** The 0.015-nat margin was calibrated on D20.
- **Biased toward longer sentences:** the eligible sentences are those whose ASL video ran over 20 s.
- **Text only:** no real or monocular form is read (no How2Sign-format video); the real-signer comparison stays C20's and the reserve's.
- **Choosing it:** an independent reviewer may prefer an in-domain set. The only in-domain option breaks the never-read requirement (the 1,000, read by v1 in Phase B), and would need the owner's explicit exception. This rule does not take it.

## 4. Reads and the decision

**Draws:** 201–232, 32 fresh word draws, never used by any read (A5 1–8, W5 9–32, the release selector's draft 101–124, the gate 200, the smoke 199). Each is a best-of-16 v3d cache of every entry any form signs on these sentences, by the official recipe: W14b step 30000, gains on, guidance 1.5, seeds `rerank_seeds(draw_seed(e, K), 16)` (`round20_word_cache.py --entries-file`). Four groups of 8 for C: 201–208, 209–216, 217–224, 225–232.

**Composed forms per draw**, at predicted timing (the duration model −0.083, 0.3691, 18,289), on the base's margin and squeeze cap, by `rc_translate.compose`'s path:
- B;
- each composed lever alone (B+F, B+V);
- both together (B+F+V), as included.

**Per form, read per draw:**
- v1's hypothesis;
- the own and deranged reference log-likelihood per token (derangement seed 0);
- the blank's own log-likelihood at the form's own length (the blank is every channel invalid, as `blanked`);
- recogniser v2 own-word recall;
- the span's six readings.

**Units and bounds.**
- **A row without C is paired per draw:** 32 units. Its bound is the two-way percentile bootstrap: draws and sentences resampled independently, 10,000 resamples, seed 0 (`w5_variant_verdict.twoway_mean`), as W5's.
- **A row with C is paired per group:** 4 units, the consensus pick against the mean of the group's 8 base draws (the expected value of a random draw, as lever 2 measures it). Four units are too few for the bootstrap alone, so a grouped row decides on the **envelope** of the two-way bootstrap and a t interval over the 4 group means (3 degrees of freedom), as tok-read's reads do. The lower of the two lower bounds decides, and the 95% interval is the wider of the two (`stacked_read.decision_bound`). This applies to the primary and to every guard of a grouped row.

**Primary.** Likelihood margin over blank, stacked minus base, paired per unit and sentence: (own − blank)(stacked) − (own − blank)(base).
- **Non-inferiority (P1):** one-sided 97.5% lower bound above **−0.015 nats** (W5's margin).
- **Superiority (P2), fixed sequence after P1:** the same lower bound above **0**. One comparison, so no multiplicity correction.

**Guards (all required for adoption):**
- **BLEU:** stacked − base corpus BLEU per unit (base: the mean of the unit's draws), lower bound above **−0.50** (W5's margin). On these out-of-domain sentences BLEU is expected near 0 for every form, so this guard is weak.
- **Spotting:** recogniser v2 own-word recall, paired, 95% lower bound above **−0.02**.
- **Sentence-specific margin:** (own − deranged)(stacked) − (own − deranged)(base), lower bound above **−0.015 nats** (W2(b)'s guard).
- **Wrist floor (W5's rule):** if all six of the base's span readings (mean over units of each unit's sentence mean) lie inside the pinned span (`w5_variant_verdict.SPAN`, `78909b93…`), all six of the stacked form's must too. Otherwise no reading of the stacked form may lie further outside than the base's.

**Adoption.** If P1 and every guard pass, the stacked form is RC0's form. Otherwise RC0 stays on the base.

**The headline is reported either way:**
- the primary's difference with its 95% interval;
- the stacked and base margins over blank, each with its interval;
- "superior" only if P2 also holds.

**Second read: vocabulary coverage.** Content-word coverage (the kept share of non-stop tokens), stacked selection against the official one, with a 10,000-resample sentence bootstrap. It is text only and decides nothing. If it were negative, which expansion cannot produce, the verdict is void.

**Ablation, report only.** Each included lever alone against B (B+F, B+C, B+V), with the same statistics and guards, and all together (the stacked form). RC0 can then say what each lever did. No ablation row decides anything.

**Refused (no verdict written):**
- a draw's control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's own;
- a bootstrap other than 10,000;
- a draw not final, with no void reason.

**Void (a verdict is written, nothing is adopted, RC0 stays on the base; not retried):**
- a draw's control missed (another plan, set or cache; the cache not the draw's official best-of-16; a form missing; the official words not kept in order in a V form; a form off the predicted length without a cap; a likelihood missing);
- a smoke's read among the draws;
- the base's predicted lengths, or its blank's likelihoods, differing between draws (another environment);
- consensus picks not this plan's, or not one per sentence;
- a negative coverage difference.

## 5. Power and size

**Size:** 359 sentences (all eligible) × 32 draws, in four groups of 8. Eight per group follows from C's definition. Four groups (not lever 2's three) give the grouped t interval 3 degrees of freedom. The draw count is fixed whichever levers enter.

**The planning model (W5's).** Per unit and sentence, D = sᵢ + dᵤ + e:
- sᵢ ~ N(0, ρσ²) and e ~ N(0, (1 − ρ)σ²), with σ = SE₁√359;
- per draw, d ~ N(0, (r·SE₁)²);
- per group (a pick against its group's mean draw), d ~ N(0, (r·SE₁)²/4), and the residual variance is (1 − ρ)σ²(1 + 1/8).

SE₁ is D20's one-draw SE scaled to 359 sentences: 0.0068 central, 0.0077 conservative. The proxies are A5's (ρ 0.27, r 2.39) and the shuffle's (ρ 0.41, r 1.46). FLORES may differ; these are How2Sign figures.

**Calibration, by simulation** (`stacked_read.py calibrate`: 4,000 simulated reads, 2,000 resamples each, true difference 0, one-sided level 0.025; Monte Carlo SE about 0.0025). The rate at which each lower bound lies above the true value:

| Proxy, units | Draw SD | Two-way bootstrap | t over units | **Decides** | Its rate |
|---|---|---|---|---|---|
| A5, 4 groups | as planned | 0.020 | 0.040 | envelope | **0.014** |
| A5, 4 groups | doubled | 0.045 | 0.031 | envelope | **0.022** |
| shuffle, 4 groups | as planned | 0.015 | 0.065 | envelope | **0.014** |
| shuffle, 4 groups | doubled | 0.026 | 0.046 | envelope | **0.019** |
| A5, 32 draws | as planned | 0.022 | 0.095 | bootstrap | **0.022** |
| A5, 32 draws | doubled | 0.026 | 0.047 | bootstrap | **0.026** |
| shuffle, 32 draws | as planned | 0.024 | 0.203 | bootstrap | **0.024** |
| shuffle, 32 draws | doubled | 0.024 | 0.098 | bootstrap | **0.024** |

- **Every deciding bound is at or within Monte Carlo error of 0.025.**
- **With 4 groups neither bound alone holds:** the bootstrap reaches 0.045 when draw effects are twice the planned size, and the t interval 0.065 under the shuffle proxy. Their envelope stays at 0.014–0.022.
- **Over 32 draws, a t interval alone would be badly anti-conservative** (up to 0.20), since it ignores the sentence variance. So the draw rows keep W5's bootstrap.

**Power, by the same simulation** (1,500 simulated reads, 1,000 resamples each). Each cell gives central / conservative SE₁; P2 at a true +0.015 equals P1 at 0.

| Units | P1 passes if true effect 0 | P1 at +0.008 | P2 at +0.015 | P2 at +0.030 |
|---|---|---|---|---|
| 32 draws (no C), A5 | 0.88 / 0.80 | ≥ 0.99 | 0.88 / 0.80 | 1.00 |
| 32 draws (no C), shuffle | 0.87 / 0.79 | ≥ 0.99 | 0.87 / 0.79 | 1.00 |
| 4 groups (with C), A5 | 0.46 / 0.36 | 0.81 / 0.71 | 0.46 / 0.36 | 0.95 / 0.90 |
| 4 groups (with C), shuffle | 0.59 / 0.50 | 0.94 / 0.88 | 0.59 / 0.50 | 1.00 / 0.98 |

The envelope costs the grouped rows power; that is its price for holding the level with four units.

- **Expected effects (local, D20):**
  - consensus +0.022 to +0.043 nats (held out, 8 draws);
  - vocabulary about +0.008 (n't → not alone; FLORES has fewer contractions, so V's effect here rests on gated words and names);
  - finger filter E about +0.002.
- **P1 fails at a true effect of 0** 12% to 64% of the time, so a failure is weak evidence of harm. With C included it fails at 0 more often than not; with C's expected +0.022 or more, P1 passes in at least 0.95 of simulated reads under either proxy.

## 6. Running it: write-once, first read stands (W2(b)'s conventions)

**Pods:** four L40S (`GPU_STRICT=1 GPU="NVIDIA L40S"`). Pod p reads draws 201+p, 205+p, …, 229+p (eight each).

**Smoke first, per pod.** Nothing decides on it.
1. **The engine's reproduction:** the official form composed by this code from a10's stored cache on D20's first 32 sentences must equal a10's stored shard exactly, in plan and motion row, with the blank@predicted likelihood within 1e-3. No composed D20 form is read by any instrument.
2. **Every composed path** (B, B+F with E, B+V, B+F+V) on 5 How2Sign c02 train sentences, with a 4-sample cache at draw 199, uploaded under `smoke/`.

**Preflight**, before any declared read:
- the declared SHA;
- nothing standing outside `smoke/`, `partial/`, `logs/`, `void/`, `started/`, `inputs/`, `caches/`, `draws/` and `consensus/`;
- no void;
- every stored `control.json` by this code in this environment record;
- a cause after any earlier declared run;
- a start marker without its log refuses, unless named abandoned with "pod <id>";
- every seen draw named in `RECOVER_DRAWS`.

**Caches may run first** (`STK_CACHE_ONLY=1`). They need the stored gate and this declaration, not the lever verdicts, and no instrument reads a fresh sentence there. The plan (section 2) is made before the first read and refuses until every verdict is stored.

**Start marker:** `started/v1-<digest>-<UTC>p<pod>.json` before the first declared read, checked again after writing.

**Per draw:**
- run, then control, then uploads to `draws/draw{K}/`: points, shard, `control.json` last;
- a control miss writes a void marker and promotes the failed draw;
- any void marker stops every pod before its next draw;
- a failure uploads to `partial/<run>/` only, and a draw seen there is only ever recovered (`recover-draw`).

**Consensus** (CPU, `STK_PHASE=consensus`): per group and per form family, after the group's 8 draws are final. Pairwise frame-aligned body and hand distances on the stored v1-view points, each part divided by its median over every pair in the group, then averaged; the smallest mean distance wins (`scripts/phase3/lever23.py`'s scorer). Written once to `consensus/group{g}.json`.
- `consensus` runs only under the declared SHA (`STK_DECLARED`), and reads only draws whose control names that SHA and this code digest. Each group file records its code digest and the declared SHA. The preflight and the verdict both refuse any consensus file written by other code or under another rule.
- At predicted timing every draw of a sentence shares its frame plan. Only a squeeze cap (W5's V2 or V3 as the base) can make the draws' lengths differ; then each draw's points are first resampled in normalised time to the sentence's shortest draw (points linearly, validity by the nearest frame). Fixed now, before W5's verdict.

**Verdict** (CPU): `verdict.json` last of all. It records:
- this file's SHA-256 and its declaration time;
- every lever verdict's key, SHA-256 and stored `LastModified` time.

**No outcome figure** goes to stdout or a log; the runs' own output stays on the pod.

**Timeouts:**

| Step | Timeout |
|---|---|
| Cache shard | 6 h |
| Draw run | 2 h |
| Control | 15 min |
| Upload | 20 min |
| Consensus | 2 h per group |
| Verdict | 3 h |
| Smoke check | 1 h |
| Other steps | 30 min |

**Budget:** 48 h per pod, checked before every draw.

## 7. The gate job (a measurement, not a decision read)

The thresholds are those of `reports/vocab_expansion.md` section 2, fixed in `vocabulary_expansion.GATE` and `LETTER_CHECK`. The job (`scripts/vocab_gate.py`, `runpod/fleet/vocab_gate.sh`) measures; the code applies the thresholds.

**What it measures:**
- **Entries:** 706 labelled candidates, 31 free-fix targets with no stored G1, 200 incumbents and 26 letters: 963 entries in all.
  - The targets are r10 entries a free fix reaches on D20 outside the rater draw or on the fresh set: what, numbers 5–40, ordinals, possessive nouns.
  - **The rater draw's texts are left out** of incumbent and target selection. Its 260 clips are excluded, and so is every D20 sentence sharing one of their normalised texts. That leaves 239 D20 sentences, with 312 labelled official entries, from which the 200 incumbents are the first by sha256.
- **Samples:** each entry gets 16 fresh samples at draw 200, each read by v3d and v2. From them come draw agreement, v3d's choice and, for letters, the handshapes.
- **Real letters:** ASLLVD train (50, centroids and copy threshold) and val (9, held out). Never test.
- **A letter's shares are over all 16 of its samples.** A sample with no measured handshape counts as a miss, and as no copy. A letter is never judged on the few samples that happened to be measured.

**What it writes:** its lists, shards and real-letter features under `runs/<run>/`, then `gate.json`, last of the job's files. A cut upload leaves only a `runs/<run>/` folder.

**A rerun never makes a second gate:**
- **A failed run's complete shards are finished, not re-measured.** If a failed full run left lists, real letters and every shard under `partial/<run>/full/`, a rerun finishes the earliest such run from them (`recover`) and measures nothing again. The shards must be this code's.
- **Otherwise the rerun measures again,** with the same seeds. Its `gate.json` must then be byte-identical to any stored `gate.json` (`compare-gate`), so it holds no run stamp.
- **A difference voids the gate:** a void marker is written, nothing is uploaded, and every reader, the stacked plan included, counts the gate as void.

`gate.json` holds:
- the admitted entries with their seconds and `admitted_sha256`;
- every candidate's checks;
- the G1 targets with `fix_targets_sha256`: stored A5 R5 for D20's 438, the job's 16 samples otherwise;
- the letter check and `spelling_allowed`;
- the fingerspelling name list on the fresh set with `names_sha256`: names only, the 12-letter budget, passing letters only; empty unless spelling is allowed.

**It reads no D20 sentence-level v1 outcome:**
- **No back-translator is loaded:** `vocab_gate.py` imports none, and `GuardedStore` refuses every `training-runs/back-translator*` key.
- **Under `round20/` it may open only:**
  - its own prefix;
  - `d20.json` (texts, for the incumbents and targets);
  - the rater export's `index.json` (its signs and texts, to leave the rater draw out);
  - the stacked read's `inputs/`;
  - the eight A5 caches' `index.json` (word-level v3d ranks of D20's entries: the stored G1).
- **Everything else is refused:** any other `round20/` key, so no shard, report, verdict or composed read. `tests/test_vocab_gate.py` pins this.
- **D20's texts outside the rater draw give only:** the 200 incumbents (official labelled entries by sha256) and the reachable targets.

**Cost:** 963 entries × 16 samples on 4 processes at W5's rate (2,892 samples per hour) is about 5.3 L40S-hours; at the report's 17 s per entry it is 4.6 h. About $5–6 at $1.09/h, plus a 0.3 h smoke; worst case about $11. It may run beside W5's four pods: $4.36 + $1.09 = $5.45 per hour, under $6.

## 8. Compute for the read (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Cache per draw | about 789 official entries plus gated words and letters (about 800–900) × 16 samples: 4.4–5.0 L40S-hours |
| Read per draw | 4 forms, 359 sentences, v1 and v2: about 0.5 h |
| 32 draws | about 157–176 L40S-hours |
| Smokes | about 4 h |
| **Total** | **about $175–195** at $1.09/h (161–180 L40S-hours) |
| Worst case (1.5×) | about $290 |
| Wall time | about 40–44 h on four pods ($4.36/h); three pods ($3.27/h) while W2(b)'s two run |
| Consensus and verdict | CPU, under an hour each |

**Commands, after the declaration** (from `~/.sign-translator-ops`):

```
GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh stk-smoke "STK_PHASE=draws STK_POD=0 SMOKE=1 bash runpod/fleet/stacked_read.sh"
for p in 0 1 2 3; do
  GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh stk-p$p "STK_PHASE=draws STK_POD=$p STK_DECLARED=<sha256> bash runpod/fleet/stacked_read.sh" &
done; wait
CPU=8 DISK=80 bash run_job_pod.sh stk-consensus "STK_PHASE=consensus STK_DECLARED=<sha256> bash runpod/fleet/stacked_read.sh"
CPU=8 DISK=50 bash run_job_pod.sh stk-verdict "STK_PHASE=verdict STK_DECLARED=<sha256> bash runpod/fleet/stacked_read.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/stacked-read/`.

## 9. Known when written

- **Every lever's local evidence:**
  - W5's motion split;
  - W2(b)'s local CPU read;
  - phase 3's consensus and join reads on A5's draws;
  - the vocabulary's stored-read analysis;
  - the gate's stored refusals of or, so, you, your, at, our, way, need.
- **Text-only figures of the fresh set:** coverage, length, the 31 reachable targets.
- **The simulated calibration and power of section 5.**
- **Not known:** no verdict of W5, W2(b), the consensus re-read or the gate, and no instrument read of any fresh sentence.
