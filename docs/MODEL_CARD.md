# Model card: Sign-Translator release candidate 0 (RC0)

> **RC0 (2026-12-30): the official configuration + finger filter + timed vocabulary fixes + timing floor and cap +
> modality mapping + lever L for vocabulary misses + left-margin freeze (FL0.1) + meaning guard.** The vocabulary fixes sign the negation of *n't* contractions as NOT, digits as number signs and 17
> gate-admitted words, and each added sign gets its own time. A declared read on 800 fresh sentences found that form
> (RC0 of 2026-12-24) non-inferior to the official one on every automatic reading, and better on likelihood, BLEU and the
> sentence-specific margin, with the wrist-speed guard passed (section 5). Of its likelihood gain over the official form
> (+0.0126), +0.0079 (lower bound +0.0042) is the output's own likelihood and +0.0048 comes from the blank reference,
> which is less likely at the longer length. The same words without the timing gained +0.0126 on their own output but
> failed the wrist-speed guard, so that form was not shipped.
>
> **The timing floor and cap (2026-12-25)** limits how far the added signs may lengthen a sentence (to 1.75 times the
> official length) and keeps every sign from being squeezed below about a third of its own length (a lone sign keeps its
> whole length). A second declared read, on 800 more fresh sentences, found it **non-inferior, not better**: the
> automatic reader scores it slightly lower (likelihood margin −0.0034, lower bound −0.0070; non-inferiority margin −0.015),
> mostly because the floor makes signs slower and the reader scores slower signs lower; it removes the extreme
> stretches (section 5). Automatic readers only: no Deaf reader has evaluated any output, and whether the new lengths look
> natural is unevaluated.
>
> **The modality mapping (2026-12-26)** signs modals the word plan used to drop: *will*, *gonna* and *going to* as
> FUTURE, *have to* and *must* as MUST, *may* and *might* as MAYBE, *should* as SHOULD, and *can't* or *couldn't* meaning
> inability as the single sign CANNOT (never in "It can't be true", "I can't help laughing" or "Can't you see?"). A third
> declared read, on 800 more fresh sentences, found it **non-inferior** on the likelihood margin over blank:
> **+0.0047** (95% lower bound +0.0021, above zero too, but the rule counts superiority as report only), BLEU −0.0019
> (guard passed). **Most of that gain is in the blank reference, not
> in the output:** the output's own likelihood moved +0.0010 (lower bound −0.0012: not significant) while the blank's fell
> by 0.0037. On the 899 sentences the mapping changes, the margin rose by +0.041 (lower bound +0.030), the output's own
> likelihood by −0.0070 (lower bound −0.0177) and the blank's by −0.048 (section 5). On those sentences the meaning guard
> (version 2) finds 9 modals missing instead of 314, and the share of critical items not missing rises from 63% to 81%;
> that count is text only and follows from the mapping by construction. **No Deaf reviewer has evaluated it**, and no
> fluent signer has confirmed that FUTURE, MUST, MAYBE, SHOULD or CANNOT read as intended. The meaning guard flags what is
> still lost (units, questions, names, suggestions signed with NOT) instead of hiding it (section 6).
>
> **Lever L for vocabulary misses (2026-12-29)** signs some English words the vocabulary lacks with a sign it has: an
> irregular past tense or plural by its base word from a fixed table (*said* as SAY, *made* as MAKE, *told* as TELL), and
> 934 other words by a curated concept map whose every entry is justified against an ASL-LEX or ASL Signbank gloss
> (*conference* as MEETING, *information* as INFORM); never for names, fixed phrases, modals or ambiguous forms. A first
> declared read (2,400 fresh sentences) failed only the old wrist floor; a confirmation read on **2,216 more fresh
> sentences** × 32 word draws, with that floor replaced by a wrist non-inferiority guard derived from earlier reads only,
> found it **non-inferior and better**: likelihood margin over blank **+0.0478** (95% lower bound +0.0411), of which the
> output's own likelihood **+0.0306** (lower bound +0.0242) and the blank +0.0172; sentence-specific margin +0.0429 (lower
> bound +0.0358); BLEU −0.0225 (lower bound −0.0408, guard passed); wrist guard passed. Unlike the modality mapping, most
> of the gain is in the output itself. On the 944 sentences it changes, the margin rose by +0.112 (lower bound +0.097).
> Automatic readers only: whether signers read MEETING for *conference* as intended is untested (section 5).
>
> **The left-margin freeze, FL0.1 (2026-12-30)** holds the left arm and fingers still in the 0.1 s margin around each
> word's sign, at the pose nearest the sign's own first or last left-wrist position (within 0.1 shoulder widths), so the
> left hand no longer travels in and out of every word. It changes the motion only, never the words or the timing. A
> declared two-stage read (development set, then **2,000 fresh DailyMoth news sentences** × 15 word draws; 450 FLEURS
> sentences were reported beside, deciding nothing) found it **non-inferior, not better**: likelihood margin over blank **−0.0073** (95% interval −0.0103 to −0.0044;
> non-inferiority margin −0.015), sentence-specific margin +0.0006, word spotting −0.0035 (lower bound −0.0068, guard
> −0.02), BLEU −0.0007 (guard −0.50); the project-wide wrist guard passed and both wrist aims were met. Raw wrist speed
> (shoulder widths per second) went from **1.486 to 1.420 pooled and 1.532 to 1.400 left**; the right, 1.440, is
> unchanged. All three readings are inside the real-signer span on that set (DailyMoth news; its host was seen in
> training, while the release bar is defined on unseen signers). **On that set RC0 v5 was already inside the span (1.486 /
> 1.532 / 1.440), so the freeze lowers the wrists there but is not what puts them inside; on the OpenASL sentences where
> RC0 v5 read 1.623 / 1.697 / 1.549, the same change would leave the pooled reading at about 1.557, still above the span's
> top (1.546)** (section 5). The release bar's comprehension conditions are unmeasured. The reader scores the slower left hand slightly
> lower, as it scored the floor's slower signs. Whether the held left hand looks natural is unevaluated.

**Status: research release candidate, not a translator.** No Deaf reader has evaluated any output. Every score below
comes from automatic instruments, which can't judge comprehension or ASL grammar, and the instruments disagree with each
other (section 5). The training data are held under research-only or non-commercial terms, and the weights are not
publicly releasable (section 3).

## RC0 at a glance

| | |
|---|---|
| Realistic score (official form, predicted timing) | **2.03 BLEU** on v1, mean of 24 fresh D20 draws, against **2.85** for real one-camera signing on the same set (section 5). This is the official form's; RC0's own form has been read only against it, on OpenASL (next row) |
| What ships as RC0 | Candidate v7 since 2027-01-02: candidate v6 rendered with the forearm-roll fix (`forearm-roll-v1`, `scripts/render_avatar_roll.py`; adopted by a declared no-harm read on 14 unseen FSboard persons). The motion is candidate v6's (`configs/rc0/candidate_v6.json`, the default `--config rc0`): the official configuration, every pin unchanged, plus the finger filter, the vocabulary fixes with each added sign given its own time, that time capped and floored (the timing floor and cap), the modality mapping with its CANNOT fallback, lever L for vocabulary misses (irregular inflections and a curated concept map), the left-margin freeze FL0.1 in the composition, and the meaning guard. No face or head layer, no clock-time mapping, no fingerspelled names. Until 2027-01-02 RC0 was candidate v6, the same rendered without the forearm-roll fix; until 2026-12-30, candidate v5, the same without the freeze; until 2026-12-29, candidate v4, the same without lever L; until 2026-12-26, candidate v3, also without the modality mapping; until 2026-12-25, candidate v2, also without the floor and cap |
| Timed vocabulary fixes (official + finger filter + timed fixes) | **Adopted.** On 800 fresh OpenASL sentences × 32 word draws: likelihood margin over blank **+0.0126** (95% lower bound +0.0081: non-inferior and better), BLEU +0.077 (lower bound +0.020), sentence-specific margin +0.0089 (lower bound +0.0040), word spotting −0.0002, wrist-speed guard passed (section 5). Automatic readers only |
| Timing floor and cap (on top of the timed fixes) | **Adopted: non-inferior, not better.** On 800 more fresh OpenASL sentences × 32 word draws, against the timed fixes alone: likelihood margin over blank **−0.0034** (95% lower bound −0.0070; non-inferiority margin −0.015), BLEU −0.005, sentence-specific margin −0.0081 (lower bound −0.0119), word spotting +0.0066 (lower bound +0.0044), raw pooled wrist speed 1.694 → 1.629; sentences over twice the official length 0.5% → 0.13%. The reader scores the slower signs slightly lower (section 5). Automatic readers only |
| Modality mapping with its CANNOT fallback (on top of the floor and cap) | **Adopted: non-inferior (superiority report only), mostly through the blank.** On 800 more fresh OpenASL sentences × 32 word draws, against RC0 of 2026-12-25: likelihood margin over blank **+0.0047** (95% lower bound +0.0021), of which the output's own likelihood +0.0010 (lower bound −0.0012, not significant) and the blank −0.0037; BLEU −0.0019 (lower bound −0.019), sentence-specific margin +0.0026 (lower bound −0.0005), word spotting +0.0008 (lower bound −0.0003), wrist guard passed (raw pooled 1.632 → 1.631). On the 899 sentences it changes: margin **+0.041** (lower bound +0.030), own likelihood −0.0070, blank −0.048; missing modals 314 → 9, critical items not missing 63% → 81% (meaning guard v2, text only). Automatic readers only; no Deaf reviewer |
| Lever L for vocabulary misses (on top of the modality mapping) | **Adopted: non-inferior and better.** A first read on 2,400 fresh OpenASL sentences passed every guard except the old wrist floor, so it was not adopted. A confirmation read on 2,216 more fresh sentences × 32 word draws, against RC0 of 2026-12-26, with the floor replaced (for every later read) by a side-dependent wrist non-inferiority guard whose margin comes from earlier reads only: likelihood margin over blank **+0.0478** (95% lower bound +0.0411), own likelihood +0.0306 (lower bound +0.0242), blank +0.0172; sentence-specific margin +0.0429 (lower bound +0.0358); BLEU −0.0225 (lower bound −0.0408; guard margin −0.5, passed); word spotting +0.0002 (lower bound −0.0016, passed); wrist guard passed (base raw pooled 1.624, left 1.692, right 1.555; arm minus base +0.0020, +0.0079, −0.0040). On the 944 sentences it changes: margin **+0.112** (lower bound +0.097), own likelihood +0.072. Content words the reader recovers (report only): 7.3% → 7.7% overall, 1.7% → 8.6% of the words L maps. Automatic readers only; no Deaf reviewer |
| Left-margin freeze FL0.1 (on top of lever L) | **Adopted: non-inferior, not better.** Two-stage declared read; stage B on 2,000 fresh DailyMoth sentences × 15 word draws (450 FLEURS sentences reported beside, deciding nothing), against RC0 of 2026-12-29: likelihood margin over blank **−0.0073** (95% interval −0.0103 to −0.0044; margin −0.015), sentence-specific margin +0.0006 (−0.0019 to +0.0032), word spotting −0.0035 (lower bound −0.0068; guard −0.02), BLEU −0.0007 (−0.040 to +0.033; guard −0.50), project-wide wrist guard passed, wrist aims met. Raw wrist speed 1.486 → **1.420** pooled, 1.532 → **1.400** left, right 1.440 unchanged: all inside the real-signer span on that set, **where RC0 v5 was already inside**; on v5's OpenASL levels the same change would leave pooled at about 1.557, above the span's top 1.546 (section 5). Automatic readers only; no Deaf reviewer |
| Untimed vocabulary fixes (the stacked candidate) | **Not shipped.** Better reader scores, but it failed the wrist-speed guard twice: the added signs were squeezed into the same predicted length (section 5) |
| Negation | The *n't* contractions are now signed with NOT (2 of the 10 demo sentences become complete). The fix has no scope, so a suggestion ("Why don't you sit down?") is signed WHY NOT SIT DOWN; the meaning guard labels that **incomplete**. Whether signers read the result as intended is untested (section 6) |
| Modality | **Mapped since 2026-12-26** to FUTURE, MUST, MAYBE, SHOULD and CANNOT where the English has a modal the vocabulary can sign; on How2Sign training text, critical modal uses missing fall from 2,586 to 594 of 6,419, and 1,838 become uncertain: signed by mapped signs a signer has not confirmed (meaning guard v2). *would*, *had better* and *could* meaning past ability stay unmapped (CAN is not among the gate's recognised targets). Whether signers read the mapped signs as intended is untested (section 6) |
| Names | Not fingerspelled: a dropped name is flagged only by the meaning guard's opt-in version 2 (section 6) |
| Deaf evaluation | **None yet.** Comprehension, naturalness and grammar are unmeasured |
| Weights | Not publicly releasable as trained (licence audit, section 3) |

Every number in this card is copied from a recorded read. The source is named beside it: a section of
[`NEXT_PHASE_PLAN.md`](NEXT_PHASE_PLAN.md) (by its heading and time), a committed report in `reports/`, or the
[README](../README.md).

**Measured for this build** (2026-12-21, on the Mac; not reads of any declared rule):
- the speeds and memory in section 7;
- `verify` rebuilding 260 of 260 stored official export states with identical SHA-256;
- the 1,030 stored words: the union of the two word caches' entries (705 and 894), whose 569 shared entries hold the
  same chosen sample;
- the CPU-against-GPU difference of about 1e-3 for a locally generated word. This was a one-off probe: two entries
  (*answer*, *bad*), sample 0 regenerated on CPU, largest absolute difference per channel 2e-5 to 1.9e-3, same frame
  count, different SHA-256;
- the installed Blender, 5.3.0 (build 02f0899d78e3), which every RC0 render records.

## 1. What the system does

`scripts/rc_translate.py "English sentence" --out video.mp4` turns one English sentence into a short video of a 3D
avatar. It writes a JSON record with the configuration, its hashes, the model ids, the code digest and the timings. RC0
is the official configuration (steps 1 to 4) plus the finger filter, the timed vocabulary fixes, the timing floor and cap,
the modality mapping, lever L for vocabulary misses and the meaning guard (item 9, candidate v5). The guard reads only the word plan; the record and the
printed line say what meaning was lost.

1. **Word plan.** The sentence is matched against a fixed vocabulary of single isolated signs: 2,378 entries, the "r10"
   vocabulary (`reports/phase3_coverage_and_tokenizer.md`). The longest match wins, with an inflection fallback; stop
   words and unknown words are dropped. Words stay in **English order**.
2. **Words.** Each word is a clip generated by the prior W14b (an autoregressive transformer over the codes of
   tokenizer d2). For each word, 16 samples were generated and recogniser v3d kept the one it rated highest ("best of
   16"; README section 4.4). For 1,030 entries the chosen sample is stored. Any other word is generated on the Mac's CPU
   with the same recipe.
3. **Composition.** Each clip is cut to its sign core (sign-fitted cores, margin 0.1 s). The cores are crossfaded into
   one sentence whose length a text-only model predicts: `seconds = max(-0.083 + 0.3691 x tokens, 0.5)`, a least-squares
   fit on 18,289 How2Sign train records with a 0.5 s floor (`reports/round20_dev.md`, line 148; the pin
   `--expect-duration-model=-0.083,0.3691,18289` is in plan, "Rater read 1: tool fixes and the official arm's export",
   2026-11-02 21:17 UTC).
4. **Avatar.** The motion is retargeted onto a MakeHuman rig and rendered headless in Blender (EEVEE, 768 px, one fixed
   front camera). See [`AVATAR_RENDER.md`](AVATAR_RENDER.md).

5. **RC0 candidate v1** (`--config rc0-candidate`, `configs/rc0/candidate_v1.json`; section 8): the official form
   plus four components, each pinned to the stored verdict or module version it comes from.
   - **F, finger filter E:** a 5 Hz, 4th-order zero-phase low-pass on the composed state's finger channels only.
     W2(b)'s declared read adopted it on the official base (R2 `round20/w2b-fingers/verdict.json`): finger speed 0.67×
     [0.66, 0.68], likelihood over blank +0.0037 (adjusted lower bound +0.0013), spotting -0.0016 (guard passed),
     two-view finger agreement 1.5% to 4.1%.
   - **V, vocabulary free fixes:** contractions (*don't* to DO NOT, keeping NOT), digits (*3* to THREE) on the gate's
     404 recognised targets, and the 17 entries the recognition gate admitted (R2 `round20/vocab-gate/gate.json`). The
     gate refused fingerspelling (6 of 26 letters passed), so no names are spelled. Every official word is kept, in order.
   - **Meaning guard** (`signtranslator/planning/meaning_trace.py`): traces negation, modality, questions, numbers and
     units, names and pronoun roles from the English to the word plan and the NMM layer's scopes. If a negation, modal or
     number is missing, or a negation was added, the output is labelled **incomplete** (section 6).
   - **NMM layer v2** (`reports/nmm_layer.md`): a negation headshake and lowered brows, the wh furrow and the yes/no
     raise, timed from How2Sign measurements. No automatic instrument reads face or head channels, so only Deaf raters
     can judge it.
   The candidate runs only when the stacked verdict switches it on. The stored verdict, pinned in the code by its
   SHA-256, did not adopt it (section 5), so `--config rc0-candidate` falls back to the official form (with the meaning
   guard on, which changes only the record) and says so. **Candidate v1 is not RC0.**

6. **Candidate v2, RC0 until 2026-12-25** (`--config rc0-candidate-v2`; `configs/rc0/candidate_v2.json`; section 8):
   the official form plus
   - **F, the finger filter**, as in candidate v1;
   - **V, the vocabulary fixes**, the same words as candidate v1 (contractions, digits on the gate's 404 targets, the 17
     admitted entries; no fingerspelling), **with each added sign given its own time:** the sentence's length is the
     predicted length, lengthened just enough that its density (signs per second) is never above the official form's and
     no official sign gets fewer frames (`signtranslator/generation/timed_vocabulary.py`). A sentence whose words did not
     change keeps the official length;
   - **the meaning guard**, version 1 by default; `--meaning-guard v2` also makes questions, suggestions and names
     critical.
   No face or head layer: the read that adopted this form had none (`--nmm` remains an opt-in illustration). The form is
   the timed vocabulary read's, computed by that read's own code: on the read's five train smoke sentences, the entry
   point gives the same words, the same frames and the same composed state, bit for bit, as the read's code
   (`reports/rc0_candidate_v2_reproduction.json`). It runs only when the read's stored verdict, pinned in the code,
   switches it on; it does (section 5). Otherwise `--config rc0-candidate-v2` falls back to the official form with the
   meaning guard and says so. The official form stays reachable as `--config rc0-official`.

7. **Candidate v3, RC0 until 2026-12-26** (`--config rc0-candidate-v3`; `configs/rc0/candidate_v3.json`;
   section 8): candidate v2, every other field unchanged, with the **timing floor and cap** in place of the timed fixes'
   timing (`signtranslator/generation/timing_floor_cap.py`):
   - **cap:** the timed fixes may lengthen a sentence to at most 1.75 times the official length (1.75 is the 95th
     percentile of real over predicted length on How2Sign training sentences);
   - **floor:** the sentence is then lengthened until no sign is resampled below 0.365 of its own sign core (the median
     ratio of a sign's continuous duration to its sign-fitted span over ASLLRP training occurrences); when only one sign
     is selected, it keeps its whole core (a design choice, not a fitted constant). The floor overrides the cap.
   The rule reads the text and the pinned plan model only, so it is the same in every draw. "Here's another one." now
   lasts 44 frames instead of 129 (the cap), and "tree" 25 frames instead of 12 (a lone sign at its whole length). The
   form is the timing floor and cap read's, computed by that read's own code: on its seven train smoke sentences (a
   sentence where the cap binds and a single-sign one among them) and on "tree" and "Here's another one.", the entry point
   gives the same words, frames, plan cores and composed state, bit for bit, as the read's code
   (`reports/rc0_candidate_v3_reproduction.json`). It runs only when **both** stored verdicts pinned in the code switch it
   on: the timed vocabulary read's (through candidate v2) and the timing floor and cap read's. Both do (section 5). If
   only the first does, `--config rc0-candidate-v3` runs candidate v2; if neither, the official form with the meaning
   guard. Each fallback is printed, named on the output line (`form: rc0-candidate-v2 (FALLBACK: <reason>)`) and recorded.

8. **Candidate v4** (`--config rc0-candidate-v4`; RC0 from 2026-12-26 to 2026-12-29; `configs/rc0/candidate_v4.json`;
   section 8): candidate v3, every other field unchanged, with **P, the modality mapping and its CANNOT fallback**, in the
   word plan (`signtranslator/generation/meaning_pack.py`):
   - **the mapping** (`vocabulary_expansion.map_modality`, unchanged): a modal the word plan would drop is signed by a
     vocabulary sign the recognition gates passed: *will*, *gonna*, *going to* as FUTURE; *have to*, *must*, *gotta* as
     MUST (MUST passed the second gate, `round20/vocab-gate-v2/gate.json`, so the fixes' targets are both gates' 405);
     *may*, *might* and epistemic *could* as MAYBE; *should* as SHOULD;
   - **the CANNOT fallback:** *can't* and *couldn't* meaning inability are signed with the single sign CANNOT, since
     CAN NOT is not available (CAN is not a recognised gate target). Never for an epistemic reading ("It can't be true",
     "You can't be serious", "You can't have seen it"), for "can't help", or for an *n't* that negates nothing ("Can't
     you see?"). *couldn't* as CANNOT loses its past sense, so the guard counts it as uncertain;
   - **off:** the clock-time mapping (TIME + number signs) and fingerspelled names were read beside it, report only: too
     few clock times to power, and the declared letter check refused the prior's letters.
   The plan is the meaning pack read's decision arm R+P, computed by that read's own code (`meaning_pack_read.selection`,
   `timing_record` at the floor and cap, `compose_at`). Over the read's 1,803 stored sentences, the entry point gives the
   same words and frames as the read recorded for every one (900 of them changed by the mapping), and on the read's seven
   train smoke sentences the same composed state, bit for bit, as the read's code, for candidate v4 and for candidate v3
   (`reports/rc0_candidate_v4_reproduction.json`). On the demo, "She can't come to the party tonight." becomes SHE CANNOT
   COME PARTY TONIGHT (candidate v3: SHE NOT COME …, which reads "she does not come"). It runs only when **three** stored
   verdicts pinned in the code switch it on: candidate v3's two and the meaning pack read's. All three do (section 5). If
   the meaning pack check fails, `--config rc0-candidate-v4` runs candidate v3; if the floor and cap check fails too,
   candidate v2; if all fail, the official form with the meaning guard. Each fallback is printed, named on the output line
   (`form: rc0-candidate-v3 (FALLBACK: <reason>)`) and recorded.

9. **Candidate v5** (`--config rc0-candidate-v5`, RC0 from 2026-12-29 until 2026-12-30; `configs/rc0/candidate_v5.json`;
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
   its `timing_record` at the floor and cap, the meaning pack read's `compose_at`). Over the confirmation read's 2,216
   stored sentences the entry point gives the words and frames the read recorded for every one (944 of them changed by L;
   `reports/rc0_candidate_v5_golden_verify.json`). L changes none of the 18 demo sentences; on sentences written to show
   it, "He said they made dinner." becomes SAY MAKE DINNER (candidate v4: DINNER) and "She told me about the conference."
   SHE TELL ABOUT MEETING (candidate v4: SHE ABOUT; `reports/rc0_candidate_v5_demo_golden.json`). It runs only when
   **four** stored verdicts pinned in the code switch it on: candidate v4's three and the confirmation read's, which must
   be adopted **and** better than candidate v4. All four do (section 5). If the L check fails, `--config rc0` runs
   candidate v4; then candidate v3, v2 and the official form, as above. Each fallback is printed, named on the output line
   (`form: rc0-candidate-v4 (FALLBACK: <reason>)`) and recorded.

   Known limits: the reader is scored against English, so a mapped sign (MEETING for *conference*) may get less credit
   than it deserves; the vocabulary's clip for a mapped gloss may be a different variant from the lexical source's sign;
   some mappings are broad (*community* → CITY); the concept map uses ASL-LEX (CC BY-NC) and ASL Signbank glosses (their
   own terms), recorded in `reports/release_licence_audit.md`.

10. **RC0: candidate v6** (`--config rc0`, the default, also `--config rc0-candidate-v6`; `configs/rc0/candidate_v6.json`;
   section 8): candidate v5, every other field unchanged, with **FL0.1, the left-margin freeze**, in the composition
   (`signtranslator/generation/wrist_composition.py`). In each word clip's 0.1 s margin, the left arm chain and the left
   fingers are held at the pose of the outermost margin frame within 0.1 shoulder widths of the sign's own first (or last)
   left-wrist position. The words, the timing and the right hand are candidate v5's. It runs only when **five** stored
   verdicts pinned in the code switch it on: candidate v5's four and the wrist freeze read's stage-B verdict
   (`788e7403…`, rule `8eb6f61f…`), which must be adopted. All five do (`reports/rc0_candidate_v6_switch.json`). If the
   freeze check fails, `--config rc0` runs candidate v5; then candidate v4, v3, v2 and the official form, as above. Each
   fallback is printed, named on the output line (`form: rc0-candidate-v5 (FALLBACK: <reason>)`) and recorded.
11. **RC0: candidate v7** (since 2027-01-02; `configs/rc0/candidate_v7.json`): candidate v6's motion, unchanged, rendered by
   `scripts/render_avatar_roll.py` (renderer digest `6e0caebd…`), which applies **forearm-roll-v1**: per frame, the
   forearm's roll takes the nearest equivalent turn, so the extra half-turn that pinched the wrist on 8.35% of
   development side-frames is gone. Only the forearm twist bone's roll and the wrist's local rotation change; every
   joint position is identical. It runs only while `rc0`'s configuration is candidate v6 and the stored verdict of the
   declared no-harm read (`training-runs/rc0-forearm-v7-read/verdict.json`, SHA-256 `0001973a…`, rule `69f54dbb…`,
   declared 2027-01-01 23:54 UTC) adopts it; otherwise `rc0` renders candidate v6 with RC0's own renderer (avatar digest
   `5ea19db3`, unchanged). The read: 14 FSboard persons never read before, 1,824 letter crops; frozen letter reader
   0.8306 to 0.8306 (change −0.0001, bounds −0.0027 to +0.0025, limit −0.02); no letter harmed; whole-clip error 0.1039
   to 0.1032. Record: `reports/rc0_forearm_v7_read.md`.

This is the **official composition form**: W14b, best of 16, decoder gains on, margin 0.1, predicted timing (plan,
"Rater read 1: tool fixes and the official arm's export", 2026-11-02 21:17 UTC). The entry point rebuilds all 260 of
the stored official rater-export states bit for bit (`rc_translate.py verify --count 260`: 260 of 260 identical
SHA-256).

## 2. What it does not do

- **It doesn't produce ASL grammar.** Signs follow English word order. There is no topicalisation, no spatial reference
  (loci), no classifiers and no role shift. RC0 has no grammatical facial expression; the NMM layer, which is not part
  of RC0 and is unevaluated, adds only a negation headshake and question brows. Word-for-word English order isn't ASL.
- **It doesn't sign words outside its vocabulary.** Unknown words are dropped, and so are most pronouns ("I", "you",
  "it") and names. Lever L maps some missing words to a sign the vocabulary has (an irregular form to its base word, a
  word to a curated concept sign); a mapped sign may be a different variant from the one a signer would use, and a
  word with no mapping is still dropped. RC0 signs *n't* as NOT and digits as number signs on the recognition gate's targets; other numbers
  and units (*o'clock*) can still be lost. There is no fingerspelling. The meaning guard reports a dropped negation,
  modal or number (and, with version 2, a question, suggestion or name) instead of letting it pass silently.
- **It doesn't handle speech, more than one sentence of context, or ASL-to-English.**
- **It isn't evaluated by people.** Comprehension, naturalness and correctness are all unknown.
- **It isn't for communication.** Don't use it in place of an interpreter, or for medical, legal, emergency, educational
  or any other communication that matters.

## 3. Data and licences

The generator mix (`round14b-mixed-v1`, sha `710a3941…`) holds about 158,000 training records and 203 hours (README
section 5). The corpora, their use here, and their terms:

| Corpus | Used for | Terms, as recorded | Research-only status |
|---|---|---|---|
| How2Sign | Generator, tokenizer, the duration model, sentence evaluation | CC BY-NC 4.0 (README section 13) | Non-commercial |
| YouTube-ASL | Generator, tokenizer | ID list and annotations CC BY 4.0; the videos stay under YouTube's Terms of Service | Videos and features are not redistributed |
| ASLLRP DAI 2: ASLLVD, RIT, continuous signing | Generator, the stage-2 timing model, word cores | ASLLRP Sign Bank Data Terms of Use. Permission granted on 2026-10-23 for an earlier release (the planner build in [`releases/research-v2b-planner-v2.MODEL_CARD.md`](../releases/research-v2b-planner-v2.MODEL_CARD.md)): non-commercial release of weights trained in part on ASLLRP/DAI 2, on condition that ASLLRP reviews the attribution wording first. On 2026-12-29 Carol Neidle (ASLLRP) replied that the clean-retrain plan "looks basically OK" and approved the attribution wording; the project reads this as the October permission also covering the planned clean retrain, in which ASLLRP is a much larger share (the motion generator and its vocabulary included) (section 9; plan, "ASLLRP permission confirmed for the clean build (2026-12-29)"). Data, video and annotations are never redistributed | Research and non-commercial |
| WLASL | Generator, recogniser | Research terms | Research only |
| One further lexical corpus | Generator, recogniser | Not named here pending approval under its terms (README section 5) | Research only |
| ASL Citizen | **Recogniser v3d only**, which chooses each word's best of 16 | Microsoft Research Licence Terms: non-commercial research only, no distribution of the data or modifications, use consistent with the consent (plan, source table near its start) | Research only. Using a model trained on it to choose generated words is on the consent list for review once the model is finished (plan, "Consent finding", 2026-10-31 22:36 UTC, superseded the same night by the owner's decision) |
| ASL STEM Wiki | Instruments only, never the generator (README section 5) | Not restated here | Research only |
| 2M-Flores-ASL | Held-out instrument domain only | CC BY-SA 4.0, as its manifest records it (`reports/instrument_v2_dev.md`, line 133) | Share-alike |

**Plainly:** this system rests on research-only and non-commercial data. The weights are **not released**, and the code
is Apache-2.0.

**The weights are not publicly releasable as trained** (`reports/release_licence_audit.md`, 2026-12-20). A public build
limited to How2Sign and ASLLRP data cannot ship the official path. Tokenizer d2 holds YouTube-ASL for 151.2 of its 190.3
training hours. Generator W14b and its text encoder hold YouTube-ASL for 151.2 of 202.7 hours, plus Sem-Lex and WLASL.
Recogniser v3d, which picks each word's best of 16 and gates V's admitted words, was trained mostly on ASL Citizen,
Sem-Lex and WLASL. The licence audit estimated a clean retrain at 90–130 L40S hours ($80–140), covering training and one
selector read. The clean-retrain plan (`reports/research/clean_retrain_plan.md`, 2026-12-29, section 6) adds a
release-decision read on a fresh set and puts the recommended path at about 346 L40S hours, about $380 (range $330–420);
its minimum path is about 125–155 hours ($135–170). The quality risk is large and unmeasured; the plan's first stop/go
check, the clean tokenizer (stage C1), costs about $8.
Weight release is deferred to the owner's consent decision. RC0 is a research release of code, documentation,
evaluation and avatar demos. Video of real people stays in private storage and is never redistributed. The demo videos show only the
rendered avatar. Their English sentences come from How2Sign (CC BY-NC 4.0), or were written for the demo.

## 4. How it is measured

- **Back-translator v1** is the only accepted sentence instrument. It reads motion (48 projected points) and writes
  English, which is scored with BLEU against the real sentence. Even real signing reads only about 4 on it. It was
  fine-tuned on How2Sign, and its fine-tuning lists include 234 of D20's clips and 455 of C20's (README section 5).
- **Controls on every read:** blank motion of the same length, the same words shuffled, and other sentences' words.
  **Likelihood above blank** measures how much more likely the motion makes the true English than a blank does.
- **Sets:** C20 (1,000 fresh How2Sign val sentences, read once), D20 (500 development sentences, reused, so they
  flatter), and the reserve (at most 562 sentences, unread). See README section 5.

## 5. Automatic scores, with their limits

**The official read** (plan, "C20 verdict: M1 not met", 2026-10-31 23:23 UTC). This is the official form at **true
length**, the length of the real recording:

| C20, instrument v1 | Value |
|---|---|
| Composition (BLEU) | **2.400** [2.06, 2.737] |
| Real signing | 4.033 |
| Blank motion | 2.053 |
| Composition minus blank | +0.347 [+0.011, +0.692] |
| Minus the same words shuffled | +0.609 [+0.262, +0.948] |
| Minus other sentences' words | +1.238 [+0.89, +1.567] |
| Likelihood above blank (real: +0.3102) | +0.0765 [+0.0525, +0.099] |
| Wrist speed against real, true length (measured on motion, no rater) | 2.64× |

Milestone M1 (2.55) was **not met**, and there was no retry.

**What RC0 actually ships is predicted timing, which reads lower.** A deployed system can't know the recording's
length, so RC0 uses the predicted length. On D20, predicted timing reads about **0.3–0.4 BLEU lower** than true length:
A5's form gives 2.402 at predicted timing against 2.780 at true length, a mean over 8 draws
(`reports/phase3_research.md`). The README's 2.855 [2.371, 3.283] for the same form at true length (README section 7.2) is
its first draw alone (plan, "A3 generated, top 10: passes its rule", 2026-11-01 06:33 UTC); 2.780 is the mean of the eight draws (plan,
"A5 result: added words not confirmed over eight draws", 2026-11-01 21:03 UTC), so the gap on eight draws is 0.38, not 0.45. The official form itself read 1.985
[1.615, 2.359] at predicted length on D20, against 2.328 at true length (README section 1 and section 7.2). C20 has **not** been read at predicted timing. Predicted lengths
run 1.198× the true length, pooled (`reports/phase3_research.md`).

**The realistic score: predicted timing, many draws.** The number a deployed system would get is the official form at
predicted timing. Averaged over **24 fresh D20 word draws** it reads **2.03 BLEU** on v1 (2.025, draw SD 0.175, range
1.74–2.35). Real **one-camera** signing on the same 500 sentences reads **2.85** [2.37, 3.35]. Real two-camera signing
reads 4.49 (`reports/gap_ledger_draft.md`, from the W5 verdict `round20/w5-variants/w5-verdict.json`,
`arms.official.bleu_per_draw`). The C20 table above is true length on one draw; it is kept as the declared M1 read, not as
the deployable number. On likelihood, composition already equals real one-camera signing (still-margin 0.396 against
0.395). The remaining gap is in BLEU, which means which words come through.

**The stacked candidate (2026-12-23): better reader scores, failed wrist guard, not shipped.** The stacked read (official + F + V,
359 FLORES-200 dev sentences no instrument had read, 32 fresh draws; rule fixed in advance in
`reports/stacked_read_rule.md`) compared the stacked form with the official form. Its stored verdict says: the stacked
form fails, and RC0 stays official.

| Stacked read, instrument v1, predicted timing | Value |
|---|---|
| Likelihood margin over blank, stacked minus official (primary) | **+0.0068**, 95% lower bound +0.0024: likelihood margin better (lower bound above 0), but no superiority is claimed because the form failed the wrist guard and was not adopted |
| Official form's margin over blank | +0.047 [0.022, 0.072] |
| Stacked form's margin over blank | +0.054 [0.029, 0.079] |
| Sentence-specific margin, stacked minus official (guard) | +0.0078, lower bound +0.0019: passed |
| BLEU, stacked minus official (guard) | +0.063, lower bound −0.013: passed |
| Word spotting, stacked minus official (guard) | −0.0013: unchanged, within its guard |
| Wrist floor (guard) | **Failed.** Pooled wrist speed 1.533 → 1.548, past the real signers' upper bound of 1.546; left wrist 1.621 → 1.637, further outside than the official form |
| Verdict | **Not adopted.** RC0 stays the official form |

**Why the wrist guard failed.** The official form's readings were not all inside the real-signer span (its left wrist
was already above it), so the rule allowed the stacked form no reading further outside than the official form's. Both
the pooled and the left-wrist readings moved further out. The ablation below points to the vocabulary fixes: alone,
they fail only the wrist guard, while the finger filter alone passes. The likely mechanism is added signs (NOT, digits,
the gated words) in a sentence whose length the duration model has already predicted from the English, so the same
seconds hold more signs and the signing gets denser and faster; this is not yet measured directly. These wrist figures are the rule's raw speed readings on FLORES,
not the 2.00× ratio to real signers quoted below for D20.

**Each lever alone (report only, not part of the verdict).** The finger filter alone passes every check (likelihood
difference −0.0011). The vocabulary fixes alone pass every check except the wrist floor (likelihood difference +0.0081,
lower bound +0.0037). This led to the timed vocabulary fixes below.

These are FLORES (Wikinews, Wikivoyage, Wikibooks) sentences, outside How2Sign's domain. BLEU there is expected near the
floor for every form, and coverage is lower (47.6% of content tokens, against 57.7% on D20), so the margins are not
comparable with the D20 or C20 figures above.

**The timed vocabulary fixes (2026-12-24): adopted, part of RC0.** The timed vocabulary read kept the vocabulary fixes' words
and gave each added sign its own time (section 1, item 6). Its rule (`reports/timed_vocab_rule.md`) was fixed before any of
its sentences was read. It compared official + finger filter + timed fixes with the official form on **800 fresh OpenASL
sentences** that no instrument had read, outside every set the project had used, × **32 fresh word draws**, with a
bootstrap over draws and videos. A second stratum of 370 fresh sentences that the fixes change served only the
changed-sentence guard.

| Timed vocabulary read, instrument v1, predicted timing | Value |
|---|---|
| Likelihood margin over blank, timed form minus official (primary; non-inferiority margin −0.015) | **+0.0126**, 95% lower bound **+0.0081**: non-inferior and better |
| Of which: the output's own likelihood | +0.0079, lower bound +0.0042 |
| Of which: the blank reference, at the timed form's longer length | its likelihood −0.0048 (a longer blank explains the English less well), which raises the margin by +0.0048 |
| BLEU, timed minus official (guard) | +0.077, lower bound +0.020: passed |
| Sentence-specific margin (guard) | +0.0089, lower bound +0.0040: passed |
| Word spotting, recogniser v2 (guard) | −0.0002 (lower bound −0.0022, floor −0.02): unchanged |
| Wrist floor (guard) | **Passed.** Raw pooled wrist speed 1.664 → 1.658; left 1.728 → 1.722, right 1.600 → 1.594. Both forms are outside the real signers' span on these sentences, as the official form already was; the rule allowed no reading further out, and none moved out |
| The 451 sentences the fixes change (guard, both strata) | +0.111, lower bound +0.093: passed |
| Verdict | **Adopted:** the timed fixes may join RC0 |

Report only, not part of the verdict:
- **Untimed fixes again fail the wrist floor** (raw pooled 1.664 → 1.690). Their margin gain is also +0.0126, all of it
  on their own output (+0.0126, at the official length, so the blank does not change), against +0.0079 for the timed
  form's own output: the timed form gives up part of the own-output gain, and the timing, not the words, keeps the wrists
  down.
- **Timing alone, with the official words,** changes the likelihood margin by −0.0008 (lower bound −0.0087): the gain
  comes from the added words, not from the longer sentences.
- **Density.** The fixes change 10.1% of the 800 sentences; the timed form is on average 3 frames longer (130.3 to 133.3
  frames, about 0.12 s) and no sentence gets denser.
- **A modality mapping on top** (*gonna*, *have to* and other modal phrases to vocabulary signs) read +0.0011 (lower bound
  −0.0015) against the timed form: a report-only arm, **not decided** there. A declared read of its own (with a CANNOT
  fallback) adopted it on 2026-12-26 (below).

**What this does and does not show.** The gain is measured by automatic readers on OpenASL captions, where the fixes
change about one sentence in ten; most of the pooled gain comes from those sentences. It says the timed form reads at
least as well as the official one on these readers, with the wrists no faster. It does not say that a signer understands
NOT, THREE or the gated words as intended, or that the added length looks natural: **no Deaf reader has seen either form**,
and the release bar's comprehension conditions remain unmeasured.

**The timing floor and cap (2026-12-25): adopted, now RC0; non-inferior, not better.** The timed fixes left two timing
defects: a sentence whose official plan is one light sign could be stretched far beyond any real length, and nothing
kept a sign from being squeezed by the text-predicted length (section 6). The timing floor and cap read compared RC0 with
the floor and cap (section 1, item 7) against RC0 with the timed fixes' timing alone. Its rule
(`reports/timing_floor_cap_rule.md`) was fixed before any of its sentences was read, and both constants were derived from
training data before it. It read **800 fresh OpenASL sentences** outside every set used before (the timed read's
included) × **32 word draws**, with a bootstrap over draws and videos; a second stratum of 300 fresh sentences the rule
changes served the changed-sentence guard, and a third of 100 where the cap binds was report only.

| Timing floor and cap read, instrument v1, predicted timing | Value |
|---|---|
| Likelihood margin over blank, floor and cap minus timed fixes alone (primary; non-inferiority margin −0.015) | **−0.0034**, 95% lower bound **−0.0070**: non-inferior. The upper bound is also below zero (−0.0002): slightly lower, not better |
| Of which: the output's own likelihood | −0.0097 (lower bound −0.0135) |
| Of which: the blank reference, at each form's own length | its likelihood −0.0063, which raises the margin by +0.0063 |
| BLEU (guard) | −0.005 (lower bound −0.038): passed |
| Sentence-specific margin (guard) | −0.0081, lower bound −0.0119: passed |
| Word spotting, recogniser v2 (guard) | **+0.0066**, lower bound +0.0044: passed (the only reading that rose) |
| Wrist floor (guard) | Passed. Raw pooled wrist speed 1.694 → 1.629 (left 1.757 → 1.689, right 1.630 → 1.570). Both forms are still outside the real signers' span on these sentences |
| Length guard: sentences over twice the official length | 0.5% → 0.13% of the 800 |
| The 459 sentences the rule changes (guard, both strata) | −0.0173, lower bound −0.0267 (margin −0.03): passed |
| Verdict | **Adopted:** the floor and cap may replace the timed fixes' timing in RC0 (non-inferior) |

Report only, not part of the verdict:
- **The cap alone is neutral and removes the long stretches.** Where the cap binds (107 sentences over the three strata),
  the cap alone changes the margin by +0.0005 (lower bound −0.019). On those sentences 74% of RC0's timed forms ran over
  twice the official length (ratio median 2.27, maximum 7.2); with the floor and cap none do (median 1.76, maximum 1.9).
- **The floor alone costs the score.** On the changed sentences the floor alone reads −0.017 (lower bound −0.027): it
  lengthens 452 of the 459 (the cap shortens 7), and the reader scores the slower signs lower, on the output's own
  likelihood (−0.050) more than on the blank (−0.032). The rule's stated check that the non-inferiority does not rest on
  the longer blank holds.
- **Length.** The average natural-set sentence goes from 134.7 to 139.2 frames (about 0.2 s), and the average density
  from 1.25 to 1.20 signs per second.

**What this does and does not show.** The floor and cap is at most slightly worse than the timed fixes' timing on this
automatic reader, and it removes the stretches a sentence could not plausibly have. It is not an improvement on the
reader: the reader prefers faster signs, and nothing here says whether people do. Whether the floored signs and the
capped lengths look natural is **unevaluated**, and **no Deaf reader has seen either form**.

**The modality mapping (2026-12-26): adopted, now RC0; non-inferior, mostly through the blank.** RC0 of
2026-12-25 still dropped most modals: on How2Sign c02/c04 training text it lost 2,586 of 6,419 critical modal uses (meaning
guard v2; `reports/meaning_pack_derivation.json`). The meaning pack read compared RC0 with the modality mapping and its
CANNOT fallback (section 1, item 8; the form R+P) against RC0 (R), both timed by the floor and cap. Its rule
(`reports/meaning_pack_rule.md`, declared 2026-12-25 15:18 UTC, before the floor and cap verdict was stored and before any
of its sentences was read) fixed the forms, the sentences, the guards and the thresholds. It read **800 fresh OpenASL
sentences** outside every set used before (the earlier reads' included) × **32 word draws**, with a bootstrap over draws and
videos; a second stratum of 831 fresh sentences the mapping changes, with the 68 natural ones it changes, made the
changed subset of **899** for the changed-sentence guards. The clock-time mapping and fingerspelled names were read beside
it, report only, and are not in RC0.

| Meaning pack read, instrument v1, floor and cap timing | Value |
|---|---|
| Likelihood margin over blank, R+P minus R (primary; non-inferiority margin −0.015) | **+0.0047**, 95% lower bound **+0.0021**: non-inferior; the lower bound is above zero too, but superiority on this margin is report only under the rule and decides nothing |
| Of which: the output's own likelihood | +0.0010 (lower bound −0.0012): not significant |
| Of which: the blank reference, at each form's own length | its likelihood −0.0037, which raises the margin by +0.0037 |
| Changed subset (899 sentences), likelihood margin (guard, margin −0.03) | **+0.041**, lower bound +0.030: passed. Own likelihood −0.0070 (lower bound −0.0177), blank −0.048: the gain there is the blank's |
| Changed subset, sentence-specific margin (guard, margin −0.03) | +0.0001, lower bound −0.0123: passed |
| Sentence-specific margin (guard, natural set) | +0.0026, lower bound −0.0005: passed |
| Word spotting, recogniser v2 (guard) | +0.0008, lower bound −0.0003: passed |
| BLEU (guard) | −0.0019 (lower bound −0.019): passed |
| Wrist floor (guard) | Passed. Raw pooled wrist speed 1.632 → 1.631. The verdict records that the base's six readings are not all inside the pinned real-signer span, and that none of R+P's lies further outside than the base's |
| Meaning precondition, text only (meaning guard v2) | Changed subset: modals missing 314 → 9, critical items not missing 62.8% → 80.8%, incomplete sentences 453 → 204, none regressed. Natural set: modals missing 35 → 9, 75.3% → 77.4% |
| Length precondition | Sentences over twice the official length: 0% → 0% of the 800 |
| Verdict | **Adopted:** P may join the base; a configuration that switches it on must cite this verdict (candidate v4 does) |

**What this does and does not show.** The mapping reads at least as well as RC0 without it on this automatic reader, and
the guards hold. The pooled gain is small, and most of it, on the 899 sentences the mapping changes almost all of it,
comes from the blank reference: the mapped sentences are longer (the added signs get their own time), so the blank at
their length is less likely, while the output's own likelihood does not rise. It is **not** evidence that the reader
understands the modal signs, still less that people do. The meaning guard's gain (314 to 9 missing modals) is text
only and follows from the mapping by construction; mapped modals stay "uncertain" in the trace until a fluent signer
confirms them. **No Deaf reviewer has evaluated it**, and whether FUTURE, MUST, MAYBE, SHOULD or CANNOT read as the English
intends is untested.

**Lever L for vocabulary misses (2026-12-29): adopted, now RC0; non-inferior and better, mostly in the output.** On RC0 v3's
outputs, 47% of the content words the reader missed were words the vocabulary lacks (`reports/evaluator_diagnostics.md`).
Lever L maps a missing single content word to an existing sign by a fixed irregular-inflection table or a curated concept map
(section 1, item 9; the form R+P+L), against RC0 of 2026-12-26 (R+P), both timed by the floor and cap. **A first declared read**
(`reports/lexical_miss_rule.md`, declared 2026-12-27 04:05 UTC; 2,400 fresh OpenASL sentences × 32 draws) passed every guard
except W5's wrist floor, a comparison of point means with no interval that a base already outside the real-signer span fails
on any increase, however small; L was not adopted. **A confirmation read** (`reports/lexical_miss_confirm_rule.md`, declared
2026-12-28 04:40 UTC, before any of its sentences was read) asked the same question once more on **2,216 fresh OpenASL
sentences** (from the same video population, outside every text and clip of the earlier reads, the first L read's included)
× **32 word draws**, with the same lever frozen, the same guards and thresholds, and the wrist floor replaced by a
side-dependent non-inferiority guard: for each raw wrist reading, the one-sided 97.5% bootstrap bound of arm minus base on
the side away from the real-signer span must stay within 2.5% of the span's width (derived from the earlier declared reads'
stored wrist readings only). That guard replaces W5's floor for every later declared read. The redesign was motivated by L's
first result; the margin's derivation does not use that read's numbers.

| Lexical-miss confirmation read, instrument v1, floor and cap timing | Value |
|---|---|
| Likelihood margin over blank, R+P+L minus R+P (primary; non-inferiority margin −0.015) | **+0.0478**, 95% lower bound **+0.0411**: non-inferior and, by the rule, superior |
| Of which: the output's own likelihood | **+0.0306** (lower bound +0.0242) |
| Of which: the blank reference, at each form's own length | its likelihood −0.0172, which raises the margin by +0.0172 |
| Changed subset (944 sentences), likelihood margin (guard, margin −0.03) | **+0.112**, lower bound +0.097: passed. Own likelihood +0.072 (lower bound +0.057), blank −0.040 |
| Changed subset, sentence-specific margin (guard, margin −0.03) | +0.101, lower bound +0.084: passed |
| Sentence-specific margin (guard, natural set) | +0.0429, lower bound +0.0358: passed |
| Word spotting, recogniser v2 (guard) | +0.0002, lower bound −0.0016: passed |
| BLEU (guard, margin −0.5) | −0.0225 (lower bound −0.0408): passed |
| Wrist guard (raw readings; delta 0.0172 pooled, 0.0176 left, 0.0203 right) | Passed. Base above the span on pooled (1.624) and left (1.692): upper bounds of arm minus base +0.0060 and +0.0131, within delta. Base inside on the right (1.555): arm minus base −0.0040, bounds −0.0076 to −0.0002, within the span plus delta |
| W5's wrist floor (report only under this rule) | Fails: the left raw mean rises 1.692 → 1.697 |
| Content words the reader recovers (report only) | All content words: 7.3% → 7.7%. The 1,359 words L maps: 1.7% → 8.6% (14.1% counting a synonym of the reference word) |
| Verdict | **Adopted and superior:** L may join RC0 candidate v4; candidate v5 cites this verdict (`70e997e4…`) and the first read's (`ae79cc64…`) |

**The wrist drift ledger** (report only; `reports/wrist_drift_ledger_v5.json`, from `rc0_candidate_v5_check.py ledger`) adds up
each adopted lever's change in mean raw wrist speed, each measured on its own read's sentences:

| Lever | Change, raw pooled / left / right | Cumulative |
|---|---|---|
| Finger filter | not measured (finger channels only) | |
| Timed vocabulary fixes | −0.0063 / −0.0062 / −0.0063 | −0.0063 / −0.0062 / −0.0063 |
| Timing floor and cap | −0.0642 / −0.0682 / −0.0603 | −0.0705 / −0.0744 / −0.0666 |
| Modality mapping | −0.0015 / −0.0039 / +0.0008 | −0.0720 / −0.0783 / −0.0658 |
| Lever L | **−0.0006 / +0.0053 / −0.0065** | **−0.0726 / −0.0730 / −0.0723** |

After L the readings are 1.623 / 1.697 / 1.549: pooled and left stay above the real-signer span (by 0.077 and 0.082); the
right is inside. The release bar
(every reading inside the span) is **not met**. The ledger's change is, as for every row, the difference of each form's mean
over its own readings. The guard instead pairs each sentence and draw and leaves out the pairs where either form has no
reading (for example a sentence of which the base signed no word, which only L's form reads), so its differences above
(+0.0020 / +0.0079 / −0.0040) differ from the ledger's.

**The left-margin freeze, FL0.1 (2026-12-30): adopted, non-inferior, not better.** The wrist excess after L was path, not
timing: RC0 v5 already ran at 1.39 times real length, and its wrist path was longest in the margins around each word, where
the left hand travelled to and from rest (`reports/wrist_composition_research.md`). FL0.1 holds the left arm and fingers
in those margins. Its declared read (`reports/wrist_freeze_rule.md`, declared 2026-12-30 00:40 UTC, SHA-256 `8eb6f61f…`;
an earlier declaration at 00:19 UTC was superseded before any instrument read anything, section 0 of the rule) had two
stages: a go/no-go on the development set (927 DailyMoth captions, 8 draws), then the decision on **dm70-fresh-v1-test**
(2,000 DailyMoth captions in 230 episodes × 15 word draws; the decision rests on these alone, and 450 FLEURS sentences were
reported beside, deciding nothing), against RC0 of 2026-12-29 (R+P+L), with a two-way bootstrap over draws and episodes.
DailyMoth's host was seen in training (the verdict's estimand calls it a seen host). Stage B's verdict (stored 2026-12-30
22:17 UTC, `788e7403…`):

| Check (FL0.1 minus RC0 v5) | Result |
|---|---|
| Likelihood margin over blank (primary; non-inferiority margin −0.015) | **−0.0073**, 95% interval −0.0103 to −0.0044: non-inferior, not better |
| Sentence-specific margin (guard −0.015) | +0.0006 (−0.0019 to +0.0032), passed |
| Word spotting, recogniser v2 (guard: lower bound above −0.02) | −0.0035, lower bound −0.0068, passed |
| BLEU, v1 (guard −0.50) | −0.0007 (−0.040 to +0.033), passed |
| Project-wide wrist guard | Passed |
| Wrist aim (upper bounds below −0.0172 pooled, −0.0176 left) | Met: upper bounds −0.062 pooled, −0.124 left |
| Raw wrist speed, pooled / left / right | 1.486 → **1.420** / 1.532 → **1.400** / 1.440 unchanged; span upper bounds 1.546 / 1.615 / 1.608 |
| At 3 Hz smoothing, pooled / left / right | 1.168 → 1.117 / 1.230 → 1.128 / 1.106 unchanged |
| Verdict | **Adopted (non-inferior, not superior):** candidate v6 cites it. The wrist readings are inside the span on this set, as RC0 v5's already were (1.486 / 1.532 / 1.440) |

**The wrist drift ledger after FL0.1** (`reports/wrist_drift_ledger_v6.json`, from `rc0_candidate_v6_check.py ledger`):

| Lever | Change, raw pooled / left / right | Cumulative |
|---|---|---|
| (the five rows above) | | −0.0726 / −0.0730 / −0.0723 |
| FL0.1 | **−0.0661 / −0.1321 / 0.0000** | **−0.1387 / −0.2051 / −0.0723** |

The latest levels are FL0.1's on dm70-fresh-v1-test: 1.420 / 1.400 / 1.440 raw (1.117 / 1.128 / 1.106 at 3 Hz), all inside
the real-signer span, so the ledger's release-bar flag (raw and 3 Hz) reads met. **That flag flipped because the measurement
set changed (OpenASL to DailyMoth news, a seen host), not because of FL0.1 alone: on that set RC0 v5 itself already read
1.486 / 1.532 / 1.440, inside the span.** FL0.1 lowers the wrists further (pooled −0.066, left −0.132) with meaning held. On
the OpenASL sentences of the L-confirm read RC0 v5 read 1.623 / 1.697 / 1.549; the same change there would give about
1.557 / 1.565 / 1.549, pooled still above the span's top 1.546 (an extrapolation, not a reading). The ledger file records
both (`v5_on_same_set`, `projected_on_v5_set`).
The reader scores the held left hand slightly lower (−0.0073), as it scored the floor's slower signs; no rater has seen it.

**Where RC0 stands against real signing (report only, the same read).** On the 2,000 DailyMoth sentences, with the
real signing read from the stored 224-px clips: likelihood margin over blank, real signing **0.627**, RC0 v5 (R+P+L)
**0.254**, RC0 v4 (R+P) **0.162**, the official form **0.152**; v5 minus v4 **+0.092** (95% interval +0.081 to +0.104).
RC0 v5 reaches **0.405** (0.365 to 0.447) of real signing's margin over blank. BLEU on this news domain: real **0.399**,
RC0 v5 **0.211** (both far below the 2–3 BLEU of the development set: news sentences are long and the readers were not
trained on news). **The 224-px reference likely understates real signing** for these readers: they were trained on
keypoints extracted at each video's own resolution, and at 224 px the hands are a few dozen pixels wide
(`reports/fresh_baseline_rule.md`, section 3).

**What this does and does not show.** Unlike the modality mapping, most of L's gain is in the output's own likelihood, not
the blank: the reader finds the generated signing more likely given the English when the missing words are signed by a
mapped sign. BLEU moves slightly down (within its guard), which is expected when MEETING stands for *conference*: BLEU counts
the reader's English words against the reference, and a mapped concept is often read back as a different word. The content
words the reader recovers rise mostly on the mapped words themselves. It is **not** evidence that people read the mapped
signs as the English intends: a check sheet of the 50 most frequent mappings for a fluent signer is ready
(`reports/concept_map_signer_check.md`) but not yet filled in, and **no Deaf reviewer has evaluated the output**.

All of these are automatic reader scores. A higher likelihood or BLEU is not evidence that a person understands the
output better.

**The automatic readers disagree** (an interpretation of a void read). The U1 joint reader (v1's parent fine-tuned on
How2Sign c02/c04 with both camera paths; R2 `round20/u1-joint-fit/report.json`) is **void by its own competence gate**:
on likelihood it ranks real signing below blank on both paths (one-camera -0.033, two-camera -0.043 nats), although its
BLEU over blank is +2.0 and +2.3. Its label is withheld. Read only as interpretation, the readers do not agree on what the
generated output is worth. The generated column is the official form at predicted timing on **W5's draws 9–16 only
(8 draws)**, not the 24-draw mean above. The real column is each reader's own score for real one-camera signing on the
same D20 sentences. The parent's **2.03** there is a coincidence of digits: it is not the realistic 2.03 above, which is
v1 reading the generated official form over 24 draws.

| Reader | Generated (official form, W5 draws 9–16, 8 draws) | Real one-camera, as this reader reads it | Two-camera minus one-camera, real |
|---|---|---|---|
| v1 (the declared instrument) | 2.10 | 2.85 | +1.64 |
| v1's parent | 3.07 | 2.03 | +0.10 [-0.53, +0.76] |
| One-camera mirror | 3.57 | 4.72 | -1.12 |
| U1 joint reader (void) | 3.77 | 3.81 | +0.31 [-0.28, +0.91] |

So v1 puts generated output below real one-camera signing, its parent puts it above, and the joint reader puts it level.
Most of v1's two-camera advantage looks like v1's own fit, not content. All of these readers carry an English caption
prior and may favour English-order, clean, isolated signs. **"Generated reads close to real" is not evidence that people
understand it.**

**Limits of these numbers:**
- **English word order carries about half the margin.** On D20, shuffling the words takes composition from 2.40 to 2.01
  BLEU. That removes 46% [30, 62] of its lead over blank, and about 60% on clips v1 never saw. All three instruments
  reward English order (plan, "Word-format forms through v1", 2026-11-02 18:03 UTC; measured on A5's added-words form,
  not the official arm). Much of the score is the instrument recognising English order, not signed content.
- **A still pose reads close.** A still frame of a real clip reads 2.22 on v1 (same section), so BLEU near 2.4 is weak
  evidence on its own.
- **Wrists: measured at 2.00× real speed (official form, D20); RC0 inside the span on DailyMoth news (v5 already was);
  not shown on OpenASL.** On D20, at predicted timing, the official form's wrists were measured at 2.00× [1.93, 2.09] the
  real signers' speed (`reports/w5_wrist_split.md`). That is a motion measurement, not a judgement of signing. With the
  left-margin freeze (2026-12-30), RC0's raw wrist readings on dm70-fresh-v1-test are 1.420 / 1.400 / 1.440 (pooled /
  left / right), inside the real-signer span on that set (DailyMoth news, a host seen in training). On that set RC0 v5 was already inside the span (1.486 / 1.532 / 1.440), so the freeze lowers the wrists there but is not what puts them inside; on the OpenASL sentences where RC0 v5 read 1.623 / 1.697 / 1.549, the same change would leave the pooled reading at about 1.557, still above the span's top (1.546).
  RC0 v6 was not measured on D20 or OpenASL. For the official form on D20 the wrist condition is failed. Its
  comprehension conditions are **unmeasured**, not passed or failed. Most of the excess comes from the generated words
  themselves (1.48×) and from word cores squeezed in time (1.44×).
- **Vocabulary covers 57.7% of content words.** The r10 vocabulary signs 57.7% of D20's content (non-stop) tokens, and
  57.9% on 1,534 val sentences outside C20 and the reserve. 81% of sentences lose at least 30% of their content words
  (`reports/phase3_coverage_and_tokenizer.md`).
- **One instrument, one word draw.** Different word draws alone moved the same method by 0.59 BLEU (README section 10).
  Back-translator v2 was not accepted, so nothing confirms v1's reading.
- **No Deaf evaluation result exists.** The rater pilot is rendered and one rater has it, but no answers have come back
  (plan, "Road to May 2027", 2026-12-20 08:19 UTC). The release bar's rater conditions are a comprehension lower bound
  of at least 70%, within 10 points of real signing, and negation recovered, at predicted timing on unseen signers, all
  read by Deaf raters. **None of these has been measured.** Its wrist condition is a motion measurement, failed at 2.00×
  (above).

## 6. Known failure modes

- **Dropped words change the meaning.** Pronouns, names, numbers and most rare words disappear. In the demo set, "You can
  find it almost anywhere." keeps only *can, find*.
- **Negation: signed as NOT by RC0; dropped by the official word plan.** The official word plan
  keeps only vocabulary entries, so the negation of a contraction disappears: "I don't have money" becomes MONEY, and "I
  can't go" and "I won't go" become GO. On 26,286 How2Sign training sentences (signer groups c02 and c04 only;
  `reports/meaning_trace_c02_c04.json`), the official plan loses 2,106 of 4,422 negations, and all 1,878 sentences with
  an *n't* lose one. With the contractions fix, none of those sentences loses its negation (22 negations missing
  elsewhere, 202 uncertain). With the NMM layer the headshake can also carry a negation. Whether a signer reads the
  result as negated is untested. RC0 ships with the fix (on the gate's targets): on the demo, "I don't have any money."
  is signed NOT ANY MONEY. Where *n't* also carries a modal (*can't*), NOT is signed but the modal is still missing, and
  the guard keeps the output incomplete. With `--config rc0-official` the negation is dropped and the guard labels the
  output incomplete.
- **How these training-text figures were measured.** The figures for the fixes in this section (negation, modality,
  incomplete share) apply the contractions and digits fixes in full: every contraction part and number word the
  vocabulary holds may be signed. RC0 (like candidate v1) limits them to the gate's 404 recognised targets and adds its
  17 gated words, so its own figures may differ slightly. They have not been measured on training text.
- **Known issue of RC0: suggestions signed with NOT.** The contractions fix has no scope. A suggestion such as "Why
  don't you sit down?" becomes WHY NOT SIT DOWN, and "Why not …?" keeps its NOT, so English that suggests is signed as a
  negation. The meaning guard flags it: version 1 marks the output **incomplete** because a negation was added, and
  version 2 also names the suggestion as missing. It is flagged, not repaired.
- **Modality: mapped since 2026-12-26, unconfirmed by signers.** On the same training text, the meaning trace version 1
  (`reports/meaning_trace_c02_c04.json`, every modal use, critical or not) finds 5,871 of 9,685 modal uses (61%) missing in
  the official plan and 5,669 (59%) with the fixes: *have to* is all stop words, and *will*, *could*, *may* and *might* are
  not in the vocabulary. RC0 now maps them to FUTURE, MUST, MAYBE, SHOULD and CANNOT (section 1, item 8). Counted by the
  meaning guard version 2 on critical modal uses only (`reports/meaning_pack_derivation.json`), missing ones fall from 2,586
  to 594 of 6,419 against RC0 without the mapping, and 1,838 become "uncertain": signed by a mapped sign a fluent signer has
  not confirmed. The two counts use different versions and item sets and are not comparable. Still unmapped: *would*, *had
  better*, *could* meaning past ability, an obligation after a negation word ("Nobody has to") and *may not*. *couldn't* as
  CANNOT loses its past sense. ASL often carries time and modality by a time sign or the face instead; the mapping does
  neither.
- **The meaning guard is a rule-based check, not a reader.** It labels **18.5%** of those training sentences incomplete
  under the official plan, and **11.6%** with the full contractions and digits fixes (not limited to the gate's targets). Its English rules have not been checked
  by signers. In version 1 (RC0's default), names and pronouns are traced but are not critical, so a dropped name
  ("Chicago") does not make an output incomplete; `--meaning-guard v2` makes it so. The renderer has no caption card, so
  the incomplete label is in the record and in the printed line beside the video, not in the video.
- **What the meaning guard's default version does not check.** Version 1 does not check question marking or names: it
  traces them, but a loss there does not make an output incomplete. On RC0's ten demo sentences, version 1 marks 2
  incomplete and 1 uncertain, and version 2 marks 4 incomplete and 1 uncertain, adding a yes/no question signed with no
  question marking and a sentence whose city name was dropped. Before the modality mapping (RC0 of 2026-12-25) they
  marked 4 and 6 incomplete: "She can't come to the party tonight." is now complete (SHE CANNOT COME …) and "We will
  have to wait for an hour." uncertain (WE FUTURE MUST WAIT …: mapped signs no signer has confirmed)
  ([`RC0_DEMO.md`](RC0_DEMO.md), demo v4; RC0 v6's renders, demo v6, have the same words and version-1 verdicts). These are
  verdicts on ten sentences, not a measurement. Version 2 is opt-in
  until it is reviewed.
- **English order.** A signer may not follow word-for-word English, and nobody has checked.
- **Too fast, with abrupt joins.** Wrists move about twice real speed, and the 4-frame crossfades between words can look
  abrupt. The timed fixes keep added signs from making this worse, and the timing floor slows signs that would be
  squeezed (raw pooled wrist speed 1.694 → 1.629 on its read), but the wrists stay outside the real signers' span.
- **Long expansions: capped since 2026-12-25.** *History:* with the timed fixes alone (RC0 of 2026-12-24), added signs
  could make a sentence much longer. On How2Sign c02/c04 train text (18,289 sentences, text only; the fixes change 2,839
  of them), the ratio of the timed form's frames to the official form's, over the changed sentences, had a median of
  1.13, a 95th percentile of 1.78, a 99th of 2.94 and a maximum of 8.0; 102 changed sentences (3.6%) more than doubled
  and 27 more than tripled. The extremes came from sentences whose official plan is one light sign: "Here's another
  one." went from 25 to 129 frames (5.4 s). *Now:* the timing floor and cap limits the lengthening to 1.75 times the
  official length, and only the floor can go further: "Here's another one." lasts 44 frames, and on the demo "I need 3
  apples." 58 instead of 76 ([`RC0_DEMO.md`](RC0_DEMO.md), demo v3). On the read's 800 fresh
  sentences, sentences over twice the official length fell from 0.5% to 0.13%; where the cap binds, from 74% to none,
  with a maximum ratio of 1.9 instead of 7.2 (section 5).
- **Slower signs, read slightly worse.** The floor keeps each sign at least about a third of its own length, and a lone
  sign at its whole length ("tree": 12 to 25 frames). It applies to the official signs too, so a sentence whose words did
  not change can get longer ("My brother lives in Chicago.": 42 to 58 frames). It lengthens most of the sentences it
  changes, and the automatic reader scores the slower signs lower (the floor alone, −0.017 on the changed sentences).
  The cap and floor constants come from training-data statistics (real lengths against predicted ones, real continuous
  sign durations against their annotated spans), not from what looks or reads best; keeping a lone sign's whole core is a
  design choice (an isolated sign treated as its citation form), not a fitted constant. Whether the new lengths look
  natural is **unevaluated**. The 25-frame render of "tree" fails the renderer's forearm acceptance check, as the
  earlier 12-frame official render also did ([`RC0_DEMO.md`](RC0_DEMO.md), demo v3).
- **Timing.** Predicted lengths run long on average (1.198×) and miss individual sentences by more.
- **Avatar.** Retargeting copies bone directions onto the MakeHuman default body, so hand-to-face and hand-to-hand
  contacts aren't preserved. Hands are moved out of the body by at most 15 cm, there's no lip geometry, the face is a
  rescaled MediaPipe estimate, and hair doesn't move (render record, `limitations`).
- **Words never judged.** Recogniser v3d finds the right word in its top 5 for 0.583 of generated words (README section
  3). It also chose them, so the read is circular, and no signer has judged them.
- **Locally generated words differ slightly.** A word generated on CPU follows the GPU's sampled codes, but its decoded
  values differ by about 1e-3 (2 of 2 entries checked). It is not bit-identical to the stored GPU samples, and the
  record marks such words `generated_here`.
- **Monocular hands.** Most word clips were learned from single-camera video. Real signing read through that path scores
  2.85 instead of 4.49 on v1 (README section 7.3).

## 7. Running it: what runs where

Everything below runs on the Mac (Apple silicon), with no GPU needed. These figures come from this build's runs, at one
BLAS thread under `nice`:

| Step | Where | Time | Peak memory |
|---|---|---|---|
| Build the bundle, once per configuration | CPU; reads R2 | 12 s | 1.4 GB |
| Plan and composition | CPU | under 0.1 s | |
| A stored word | R2, then a local cache | under 0.1 s, once fetched | |
| An uncached word, 16 samples plus the v3d choice | CPU | 29–39 s per word, plus about 10 s to load the models | 2.3 GB |
| Avatar render, 768 px, for a 2–3 s sentence | Blender EEVEE (Metal) | 20–27 s | about 1 GB (the whole run) |

MPS can't run generation as the code stands: the prior's checkpoint holds float64 buffers, which MPS refuses. A
sentence whose words are all stored takes about 20–28 s end to end, and each uncached word adds about 30–40 s. The
`--from-state` option renders a stored generated state without the text step.

## 8. Pluggable configuration

**Official means pinned.** A configuration is official only if its canonical SHA-256 is the one in the code
(`OFFICIAL_CONFIG_SHA256`, `96aecc9e…`; it was `a33d5515…` until the renderer gained the NMM layer's `--face-baseline-file`, which moved only the avatar code pin). Any other file, including one that says `"status": "official"`, runs only with
`--allow-candidate`, is recorded as a candidate, and is refused by `verify`.

What `configs/rc0/official.json` pins, and when each pin is checked:

| Pin | Kind | Checked |
|---|---|---|
| Vocabulary mix (`ccfd10b8…`) | SHA-256 | When the bundle is built |
| Stage-2 model (`42389ca4…`) | SHA-256 of the fitted model | When built and every time the bundle loads |
| Duration fit | Coefficients and record count (-0.083, 0.3691, 18,289), not a hash | When built and every time the bundle loads |
| Word caches (D20's `d316d544…`, the 1,000's `fecec2d0…`) | SHA-256, plus each cache's recipe settings | When the bundle is built; each stored word by its own SHA-256 when loaded |
| Decoder gains file (`1437b965…`) and recogniser v3d's run file (`3b50a816…`) | SHA-256 | When built, and again before any local generation |
| W14b checkpoint (`0a689471…`), v3d checkpoint (`0c6c10e2…`), v3d labels (`4a8be70f…`), the gains actually applied | SHA-256, and equality for the gains | Only when a word is generated here. Stored words name the checkpoint by key in their cache's settings, not by hash |
| The renderer's own code (`5ea19db3…`, was `ef63c87a…`: `render_avatar.py`, `signtranslator/avatar_render/`, and their transitive repo-import closure, 40 files, frozen in `AVATAR_IMPORTS` and re-derived by a test) | SHA-256 | Before every render |
| Avatar settings without code and library versions (`f66db03e…`) and the Blender version | SHA-256 and exact string | Before every render |
| The full render settings hash, code and libraries included (with `--nmm`, also the face baseline file's hash) | Read before the render | The render's own record must equal it, or no video is copied |

**RC0 candidate v1** (`configs/rc0/candidate_v1.json`, `--config rc0-candidate`) keeps every pin above unchanged,
and the code refuses it if any base field differs from `official.json`. It adds components that `official.json` does not
have, so the official hash is unchanged:

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `finger_filter` (F: E, 5 Hz, order 4) | W2(b) verdict key, SHA-256 `7309f0d4…`, declared rule `f83f419c…`, adopted E on official | Bundle build: the stored verdict must match, not void, adopt E on official |
| `vocabulary_gate` (V: contractions, digits, gated words; no spelling) | Gate key, SHA-256 `cbbde609…`, admitted list `7eaba69b…` (17 entries) | Bundle build: not void, no void marker, spelling refused, admitted list hash, no overlap with r10 |
| `meaning_guard` (on) | `meaning-trace-v1`, merged at `6dd8e6f` | Load: the code's version must match |
| `nmm` (on) | `nmm-layer-v2`, parameters `7d01cfa7…` | Load: the code's version and parameters must match |
| `switch` | Stacked verdict key, rule `0477f887…`, base official, levers F and V | Every run, before anything is written |

**The switch.** The candidate runs only if the stored stacked verdict exists, is the declared rule's, is not void,
included F and V, adopted `B+F+V` as RC0's form on the official base, and planned from the same W2(b) and gate objects the
configuration pins. Only those fields are read, never a score. The verdict's key, kind and rule SHA-256 are pinned in the
code, and so is the candidate file's own canonical hash (`CANDIDATE_CONFIG_SHA256`, `6a1dcc80…`): an edited candidate
file is refused. The verdict is read from R2 only, straight from the store rather than a local cached copy, and any void
marker under the stacked read's `void/` switches it off. The stored verdict's own SHA-256 is pinned in the code
(`STACKED_VERDICT_SHA256`), so the switch trusts only that exact object. That verdict did not adopt the candidate, so
the candidate never switches on: `--config rc0-candidate` falls back to `official.json`, prints why, and records `config.fallback`; with
`--require-switch` it exits non-zero instead. Named by its path, the candidate is refused without `--allow-candidate`.

**Candidate v2, RC0 until 2026-12-25** (`configs/rc0/candidate_v2.json`; `--config rc0-candidate-v2`) keeps every
official pin, like candidate v1, and the code refuses it if any base field differs. Its components:

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `finger_filter` (F) | As candidate v1 | As candidate v1 |
| `vocabulary_gate` (V's words) | As candidate v1: the same gate, options and admitted list | As candidate v1 |
| `timed_vocabulary` (each added sign's own time) | The timing rule (`timed_vocabulary.timed_frames`), its empty-sentence density 1.2824, and the timed read's stored plan by key and SHA-256 | Load: the density must be the code's and the plan the one pinned in the code. Every sentence: the read's own timing code (and its timing checks) gives the words and frames, and the composed state must equal the read's own composition bit for bit, or nothing is written |
| `meaning_guard` (on) | `meaning-trace-v1`; `--meaning-guard v2` opt-in | Load: the code's version must match |
| `switch` | The timed vocabulary read's verdict key, its declared rule, base official, decision: the timed form against the official form | Every run, before anything is written |

It has no `nmm` component and no draw consensus: the read's form had neither.

**Its switch.** Candidate v2 runs only if the stored verdict of the timed vocabulary read, read from R2 only and never
from a cached copy, has the SHA-256 pinned in the code (`TIMED_VERDICT_SHA256`), is the declared rule's, is not void, has
`adopted` true and the decision "timed form against the official form", and was read under the plan pinned in the code, whose base, finger filter,
gate, words, timing rule and "no NMM" are the configuration's; no void marker may stand under the read's `void/`. Only
those fields are read, never a score. The file's own canonical hash is pinned too (`CANDIDATE_V2_CONFIG_SHA256`). The
stored verdict adopts the form, so candidate v2 is switched on. If any check fails, `rc0-candidate-v2` falls back to
`official.json` with the meaning guard, prints why and records `config.fallback`; `--require-switch` exits non-zero
instead. `build-bundle` and `verify` still default to the official configuration, and `--config rc0-official` runs it.

**Candidate v3, RC0 until 2026-12-26** (`configs/rc0/candidate_v3.json`; `--config rc0-candidate-v3`) is candidate v2
with one more component; the code refuses it if any other field differs
from the pinned candidate v2 file.

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `timing_floor_cap` (the timed fixes' frames capped at 1.75 × the official frames, then floored at 0.365 of each sign's core, a lone sign at its whole core) | The rule (`timing_floor_cap.star_frames`) and its constants (cap 1.75, floor 0.365, single sign 1.0, core margin 0.1); candidate v2 by name and canonical hash (`b142e5a4…`); the read's stored plan (`e7ee4358…`); the read's verdict (`2a86ab56…`, rule `fcf1b18b…`, decision: the floor and cap against the timed fixes' timing) | Load: the constants must be the code's, the core margin the composition's, the plan, the verdict and candidate v2 the ones pinned in the code. Every sentence: the read's own timing code and timing checks give the frames, which must start from candidate v2's timed frames; the composed state must equal the read's own composition bit for bit and every plan core must be at least its floor, or nothing is written |

**Its switch.** Candidate v3 runs only if **both** verdicts switch it on: candidate v2's switch, exactly as above (on the
pinned candidate v2 file), and the stored verdict of the timing floor and cap read, read from R2 only and never from a
cached copy, with the SHA-256 pinned in the code (`TSTAR_VERDICT_SHA256`), the declared rule's, not void, `adopted` true,
the decision "floor and cap against the timed fixes' timing", and read under the plan pinned in the code, whose base,
finger filter, gate, words, the RC0 it was read against (candidate v2 and its verdict), the timing rule and constants and
"no NMM" are the configuration's; no void marker may stand under the read's `void/`. Only those fields are read, never a
score. The file's own canonical hash is pinned too (`CANDIDATE_V3_CONFIG_SHA256`, `63d65aed…`). Both stored verdicts
adopt their form, so candidate v3 is switched on. If the timing floor and cap check fails but candidate v2's holds,
`rc0-candidate-v3` runs candidate v2; if candidate v2's fails too, the official configuration with the meaning guard.

**Candidate v4** (`configs/rc0/candidate_v4.json`; `--config rc0-candidate-v4`; RC0 from 2026-12-26 to 2026-12-29 and now
RC0's first fallback) is candidate v3 with one more component; the code refuses it if any other field differs
from the pinned candidate v3 file. Its own canonical SHA-256 is pinned too (`CANDIDATE_V4_CONFIG_SHA256`, `26539f4c…`).

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `meaning_pack` (P: the modality mapping with its CANNOT fallback, the read's form R+P; the clock mapping and names off) | The function (`meaning_pack.pack_selection`) and module, the form R+P, components `modality` on and `clock`, `names` off, base timing T*; gate v2 (`d607ff8d…`, fix target MUST) and the union of both gates' fix targets (`1c28a9ea…`, 405 entries); candidate v3 by name and canonical hash (`63d65aed…`); the read's stored plan (`e02173b3…`); the read's verdict (`47a4347e…`, rule `2d75c630…`, decision: R+P against R) | Load: the components must be the module's, the plan, the verdict, gate v2, the union and candidate v3 the ones pinned in the code. Bundle build: gate v2 not void (no void marker), not a smoke, extending the configuration's gate v1, admitting nothing, no spelling, its targets their own hash, and the union's hash the read plan's. Every sentence: the word plan is the read's own selection of R+P; its frames the read's own timing code and checks at T*, with the base R checked equal to candidate v3's form; the composed state must equal the read's own composition bit for bit and every plan core must be at least its floor, or nothing is written |

**Its switch.** Candidate v4 runs only if **all three** verdicts switch it on: candidate v3's switch, exactly as above (on
the pinned candidate v3 file), and the stored verdict of the meaning pack read, read from R2 only and never from a cached
copy, with the SHA-256 pinned in the code (`MP_VERDICT_SHA256`, `47a4347e…`), the declared rule's (`2d75c630…`), not void,
`adopted` true, decision "R+P against R", components `["modality"]`, an outcome that opens "R+P passes", read at T* under
the pinned timing floor and cap verdict, and under the plan pinned in the code, whose base, finger filter, gates and their
union, the RC0 and words it was read against, R+P's selection, timing constants and "no NMM" are the configuration's; no
void marker may stand under the read's `void/`. Only those identity, void, adoption, outcome, component and plan fields
are read, never a score. The code that makes R+P's words and frames must also be byte for byte the code the read ran
(`configs/rc0/candidate_v4_code_pins.json`, pinned by SHA-256 in the code: every repo file a fresh process loads while
the entry point makes R+P's words and frames, 177 files including the mapping, the read's selection and timing, the meaning
trace, the NMM layer's opener list and the proper-noun detector, each hashed at the read's declaring commit `9db0ac7`, whose
code digest is the verdict's). The files are read as bytes before any of them is imported, so an edited or broken file
switches candidate v4 off and `rc0` falls back to candidate v3, visibly, rather than stopping. Tests recompute the import
closure (it must equal the pinned set) and every hash from the commit. A committed golden (`reports/rc0_candidate_v4_golden.json`: per stored sentence, its id and a hash of the words and frames the read
measured for R+P; no text) was reproduced on all 1,803 sentences through the entry point's own plan path on the pinned
code (`reports/rc0_candidate_v4_golden_verify.json`), and a test holds that verification to the pinned code. All three stored verdicts adopt their form, so `rc0-candidate-v4` runs candidate v4. **The fallback chain:** if
the meaning pack check fails but candidate v3's holds, it runs candidate v3; if the timing floor and cap check fails
too but candidate v2's holds, candidate v2; if all fail, the official configuration with the meaning guard. Each step
prints why on stderr, names the form that ran on the output line (`form: rc0-candidate-v3 (FALLBACK: <reason>)`,
`form: rc0-candidate-v2 (FALLBACK: <reason>)`, `form: official (FALLBACK: <reason>)`) and records `form` and
`config.fallback` (with `to`); `--require-switch` exits non-zero instead.

**Candidate v5** (`configs/rc0/candidate_v5.json`; `--config rc0-candidate-v5`; RC0 from 2026-12-29 until 2026-12-30,
now candidate v6's first fallback) is candidate v4 with one more component; the code refuses it if any other field differs from
the pinned candidate v4 file. Its own canonical SHA-256 is pinned too (`CANDIDATE_V5_CONFIG_SHA256`, `36b40096…`).

| Component | Provenance pinned in the configuration | Checked |
|---|---|---|
| `lexical_miss` (L: the irregular table and concept map v2.1, any official entry; the read's form R+P+L) | The function (`lexical_miss.map_misses`) and module, the form R+P+L with targets "any", base timing T*; the concept map (file, `15e91012…`, tag v2.1) and the irregular table's hash (`e2b4ebb8…`); candidate v4 by name and canonical hash (`26539f4c…`); the confirmation read's stored plan (`8ef5c296…`); its verdict (key, kind, rule `02ea51ed…`, decision R+P+L against R+P; its SHA-256 is pinned in the code only, `LC_VERDICT_SHA256`, `70e997e4…`); the first lexical-miss read's verdict (`ae79cc64…`, rule `e8e5545a…`, not adopted), cited | Load: everything the code pins. Bundle build: the concept map and irregular table here must be the frozen ones. Every sentence: the word plan is the read's own selection of R+P+L; its frames the read's own timing code and checks at T*, with the base R+P checked equal to candidate v4's form; the composed state must equal the read's own composition bit for bit and every plan core must be at least its floor, or nothing is written |

**Its switch.** Candidate v5 runs only if **all four** verdicts switch it on: candidate v4's switch, exactly as above, and the
stored confirmation verdict, read from R2 only and never from a cached copy, with the SHA-256 pinned in the code
(`70e997e4…`), the declared rule's (`02ea51ed…`), read by the pinned code (digest `3182cf73…`), not void, `adopted` true
**and superior** (`primary.superior` and `headline.superiority_claimed`), decision "R+P+L against R+P", an outcome that
opens "R+P+L passes the confirmation", read on candidate v4 at T* under the pinned timing floor and cap and meaning pack
verdicts, and under the plan pinned in the code, whose base, finger filter, gates, RC0, selection, frozen lever, timing
constants and "no NMM" are the configuration's; the first lexical-miss read's verdict must be stored with its pinned
bytes; no void marker may stand under the read's `void/`. Only identity, void, adoption, superiority, outcome and plan
fields are read, never a score. The code that makes R+P+L's words and frames must be byte for byte the code the read ran
(`configs/rc0/candidate_v5_code_pins.json`, pinned by SHA-256 in the code: 185 files, every file the plan path imports or
opens, the concept map and the content-word lexicon included, each hashed at the read's declaring commit `c5bf8d6`; candidate v4's 177 files are among them, with the
same bytes). An edited or broken file switches candidate v5 off and `rc0` falls back to candidate v4, visibly. A committed
golden of the read's 2,216 stored sentences was reproduced on every one through the entry point's plan path on the pinned
code (`reports/rc0_candidate_v5_golden_verify.json`), and the switch, read from R2 as `translate` reads it, was on
(`reports/rc0_candidate_v5_switch.json`). **The fallback chain:** the L check fails → candidate v4; candidate v4's fails
too → candidate v3; then candidate v2; then the official configuration with the meaning guard, each named on the output
line (`form: rc0-candidate-v4 (FALLBACK: <reason>)`) and recorded.

**RC0: candidate v6** (`configs/rc0/candidate_v6.json`; `--config rc0`, the default of `translate`, and
`--config rc0-candidate-v6`) is candidate v5 with one more component, `wrist_freeze` (FL0.1: side left, tau 0.1, margin
0.1); the code refuses it if any other field differs from the pinned candidate v5 file (`36b40096…`). Its own canonical
SHA-256 is pinned (`CANDIDATE_V6_CONFIG_SHA256`, `bd657e74…`).

**Its switch.** Candidate v6 runs only if candidate v5's switch is on, exactly as above, and the stored stage-B verdict of
the wrist freeze read, read from R2 only, has the SHA-256 pinned in the code (`WF_VERDICT_SHA256`, `788e7403…`), names the
declared rule pinned in the code (`WF_RULE_SHA256`, `8eb6f61f…`), is not void, is `adopted`, has the decision "R+P+L+FL0.1
against R+P+L" and an outcome that opens "FL0.1 passes". Only identity, void, adoption and outcome fields are read, never a
score. The freeze's code must be byte for byte the code stage B ran (`configs/rc0/candidate_v6_code_pins.json`, pinned by
SHA-256 in the code, `b2746830…`: 8 files, each hashed at the read's redeclaring commit `876d6f2`). Every sentence's
composed state is checked against the variant-aware composition of the read's own engine. An edited file or a failed check
switches candidate v6 off and `rc0` falls back to candidate v5, visibly; then candidate v4, v3, v2 and the official
configuration. The switch, read from R2 as `translate` reads it, was on (`reports/rc0_candidate_v6_switch.json`).

Coming changes plug in by configuration, once a declared read adopts them:
- **The clock-time mapping and fingerspelled names** (the meaning pack's C and S) were read beside the modality mapping,
  report only, and are not in RC0: clock times are too rare in the read's sentences to power a decision, and the declared
  letter check refused the prior's letters (6 of 26 passed). Each needs a read of its own.
- **W5's slower-wrist variants** (word core margin 0, optionally a core squeeze cap of 1.5 or 1.25) are in
  `configs/rc0/candidates/`. They run only with `--allow-candidate`, and the record says so. W5's declared read adopted
  none of them: they bring the wrists inside the real-signer span (1.47, 1.39, 1.32 against the official 1.79; span
  0.86–1.55), but cost v1 about 0.01 nats and recogniser v2 3–5 spotting points (`round20/w5-variants/w5-verdict.json`).
  Only Deaf raters can say which matters more.
- **Draw consensus** (`draw_consensus`: one cache list per draw) keeps the draw nearest the others, as phase 3's lever 2
  measured it. Its declared re-read was unresolved (+0.017 nats, lower bound +0.0016 against a bar of +0.010), so it is
  not in the candidate.
- **The vocabulary extension with fingerspelling** is on a separate branch and not merged. A configuration that names
  it is refused.

## 9. Contacts and citation

The project record is [`NEXT_PHASE_PLAN.md`](NEXT_PHASE_PLAN.md). Cite How2Sign (Duarte et al., CVPR 2021), ASLLRP
(Neidle, Opoku and Metaxas 2022, arXiv:2201.07899; DAI 2 and Sign Bank) and YouTube-ASL (Uthus, Tanzer and Georg 2023,
arXiv:2306.15162), as the README's legal section and the earlier model card in `releases/` set out.

**ASLLRP attribution.** This model was trained in part on data from the American Sign Language Linguistic Research Project (ASLLRP), Boston University, obtained through the Data Access Interface (DAI 2, https://dai.cs.rutgers.edu/dai/s/dai) and the ASLLRP ASL Sign Bank (https://dai.cs.rutgers.edu/dai/s/signbank), under the ASLLRP Sign Bank Data Terms of Use. We thank Carol Neidle, Dimitris Metaxas and the ASLLRP team. No data, video or annotation is redistributed. Please cite C. Neidle, A. Opoku and D. Metaxas (2022), arXiv:2201.07899; C. Neidle, A. Thangali and S. Sclaroff (2012), Challenges in Development of the American Sign Language Lexicon Video Dataset (ASLLVD) Corpus, LREC 2012 workshop, https://www.sign-lang.uni-hamburg.de/lrec/pub/12011.html; and each DAI dataset used (the ASLLRP continuous signing corpus and the RIT sentence collection) as its DAI page specifies. (Wording approved by ASLLRP on 2026-12-29; the same text is `ASLLRP_ATTRIBUTION` in `scripts/build_model_card.py`.)
