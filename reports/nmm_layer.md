# A rule-based non-manual marker layer: negation, wh- and yes/no questions (2026-12-21)

Report only. The layer is off by default everywhere, nothing trains, and no rule is declared. Work ran on the Mac only (CPU, `nice`, one BLAS thread, at most 2 processes of this work at a time, each under 4 GB). R2 was read, and written only by the write-once render upload at the end. No pod ran.

**Code:** `signtranslator/grammar/nmm_layer.py` (the layer), `scripts/measure_nmm_kinematics.py` (the measurement), `scripts/nmm_renders.py` (before/after renders), `--nmm` in `scripts/round15_compose_eval.py`, `--face-baseline-file` in `scripts/render_avatar.py` (with `fixed_medians` in `avatar_render/retarget.face_weights`), `nmm` in `scripts/round20_compare.py`'s pairing lists. **Tests:** `tests/test_nmm_layer.py`, `tests/test_nmm_compose_eval.py`. **Measurement:** `reports/nmm_kinematics.json`. **Previews:** `docs/figures/nmm/`.

## Answer in short

- The current system has no sentence grammar on the face or head. This layer adds three markers after composition, from the English, by fixed rules:
  - **negation:** a side-to-side headshake with lowered brows over the negated predicate;
  - **wh-questions:** furrowed brows over the question;
  - **yes/no questions:** raised brows and a slight forward head tilt over the question.
- **Every kinematic parameter is measured on real How2Sign train signing** (14,607 clips, 1,816 recording sessions, signer group c00 and every non-train partition excluded), on the channels the avatar draws:

  | Parameter | Layer value | 95% interval | Source |
  |---|---|---|---|
  | Headshake peak-to-peak yaw | **12.06°** | 11.75–12.47 | 1,826 headshakes in 1,397 negated sentences |
  | Headshake frequency | **1.20 Hz** | 1.20–1.26 | same |
  | Headshake onset vs the negated sign | **−0.05 s** | −0.16 to +0.04 | proxy (control null −0.44 s, −0.58 to −0.31) |
  | Headshake length (first to last extremum), minimum | **0.75 s** (25th pct.; median 0.96) | median 0.92–0.96 | same |
  | Brow, negation (inside the headshake), browDown L/R | **+0.0057 / +0.0054** | 0.0031–0.0085 / 0.0037–0.0083 | 1,357 sentences |
  | Brow, wh, browDown L/R | **+0.0060 / +0.0046** | 0.0019–0.0176 / 0.0016–0.0108 | 330 sentences |
  | Brow, yes/no, browOuterUp L/R, browInnerUp | **+0.040 / +0.059, +0.015** | 0.014–0.079 / 0.025–0.101, 0.005–0.051 | 323 sentences |
  | Head pitch, yes/no | **−1.39°** (chin down) | −1.84 to −0.46 | 323 sentences |

- **The headshake is clearly measurable; the brows are not much.** How2Sign's MediaPipe brow readings move little, and English-triggered sentences mix marked and unmarked ones, so the median brow displacement is small: the layer's brows barely move on the avatar. That is the honest data value. A stronger brow is a rater-arm question (section 6), not a default.
- **The automatic instruments cannot judge this layer.** Instrument v1 reads 48 arm and hand points and no face or head: its input is byte-identical with and without the layer (tested). So no v1 sanity read was run. Only Deaf raters can say whether the markers read as grammar.
- **Tests:** trigger parsing and scope, the clock, marks and manual channels untouched, default unchanged, kinematics inside the measured real ranges, no jitter added, and 23 source mutants of the triggers, scope and frame mapping, all killed. Counts are in section 5.
- **Renders:** six non-rater sentences (two negation, two wh, two yes/no), before and after, are on R2 (section 7).

## 1. Data and measurement

**Data used.** How2Sign's realigned **train** CSV (`how2sign_realigned_train.csv`, sha256 `67a8f4fb…`, 31,165 rows), minus fold component **c00** (292 rows): 30,873 rows. States: `derived/how2sign-video-estimate-v1`, the MediaPipe face blendshapes and `head_rotation` the renderer draws.

**Data not used.** No How2Sign val or test clip. D20, C20, the reserve and the 260 rater-draw sentences are all drawn from val, so none is read; C20's and the reserve's lists were not opened. Signer c00 is refused before any state is read (asserted in the script).

**Classes,** by the layer's own English rules (`nmm_layer.english_scopes`), sentences with exactly one marker type:

| Class | Train rows (c00 out) | Measured |
|---|---|---|
| negation | 4,224 | 4,202 |
| wh | 342 | 337 |
| yes/no | 377 | 335 |
| control (no marker, no `?`) | 25,812 | 9,733 (up to 6 per session) |

**Sample,** fixed before any state was read: every session holding a wh or yes/no sentence, then sessions in SHA-256 order until all negated sentences were in; in each chosen session every marker sentence and up to 6 control sentences in SHA-256 order. 14,819 clips; 212 unreadable or too short, counted and dropped.

**Headshakes.** The project's detector (`grammar_motion.nmm.oscillation_spans`, after Neidle et al. 2009): yaw of the head's forward axis smoothed at 8 Hz, at least 3 extrema, successive extrema at least 6° apart, half-cycles 0.1–0.6 s. For each detected headshake: peak-to-peak (median difference of successive extrema), frequency (1 / (2 × median half-cycle)), first-to-last-extremum duration, onset. Intervals are cluster bootstraps over sessions, 2,000 draws.

| | Negated sentences | Control sentences |
|---|---|---|
| Sentences with a headshake | **33.2%** | 14.4% |
| Headshakes per second, AUC negated vs control | **0.593** | |
| Peak-to-peak, median [95%] | **12.06° [11.75, 12.47]** | 10.88° [10.64, 11.10] |
| Peak-to-peak, 5/25/50/75/95th pct. | 7.1 / 9.1 / 12.1 / 17.8 / 30.5° | 6.9 / 8.7 / 10.9 / 14.5 / 22.8° |
| Frequency, median [95%] | **1.20 Hz [1.20, 1.26]** | 1.14 Hz [1.14, 1.15] |
| Frequency, 25/50/75th pct. | 1.04 / 1.20 / 1.50 Hz | 1.00 / 1.14 / 1.33 Hz |
| Duration, 25/50/75th pct. | 0.75 / 0.96 / 1.17 s | 0.79 / 0.96 / 1.13 s |

Negated sentences shake more often and wider, which validates the detector weakly (as the round-6 grammar measure found, 0.598). Many control headshakes are general head movement, so the negated sentences' own headshakes set the layer.

**Onset proxy.** How2Sign has no sign timing. The negated sign's time is taken as the trigger's position in the English, times the clip's duration; the onset is the start of the headshake nearest it, minus that time. Negated sentences: **−0.05 s [−0.16, +0.04]** (5th–95th pct. −4.8 to +5.8 s). The same proxy on control headshakes against a token drawn by hash: −0.44 s [−0.58, −0.31]. The intervals don't overlap, so by the rule fixed before the run the layer uses −0.05 s: the shake starts with the negated sign. The proxy is weak: ASL order differs from English, interpreters lag, and the spread is seconds wide.

**Brows and pitch.** For each marker sentence, a coefficient's clip median minus its session's control baseline (the median of the session's other control clips' medians; sessions with fewer than 2 controls dropped). Negation is read **inside the sentence's own headshakes** (1,357 sentences), because its scope is part of the sentence and a clip median dilutes it. Questions are read over the whole clip.

| Coefficient | Negation (in headshake) | wh | yes/no | Control |
|---|---|---|---|---|
| browDownLeft | +0.0057 [0.0031, 0.0085] | +0.0060 [0.0019, 0.0176] | −0.0048 [−0.0086, −0.0027] | −0.0000 |
| browDownRight | +0.0054 [0.0037, 0.0083] | +0.0046 [0.0016, 0.0108] | −0.0027 [−0.0050, −0.0016] | −0.0001 |
| browInnerUp | −0.0022 [−0.0034, −0.0015] | −0.0020 [−0.0043, −0.0003] | +0.0148 [0.0053, 0.0505] | −0.0000 |
| browOuterUpLeft | −0.0152 [−0.0203, −0.0111] | −0.0125 [−0.0259, −0.0023] | +0.0404 [0.0144, 0.0792] | −0.0001 |
| browOuterUpRight | −0.0336 [−0.0419, −0.0237] | −0.0326 [−0.0475, −0.0059] | +0.0586 [0.0252, 0.1012] | −0.0001 |
| Head pitch | −0.54° [−0.72, −0.37] (clip) | −0.38° [−1.32, +0.38] | **−1.39° [−1.84, −0.46]** | −0.00° |

The directions are the literature's: negation and wh lower the brows (down up, raise down), yes/no raises them, and yes/no tilts the head down and forward. All 15 brow intervals exclude 0, so all 15 are drawn. AUC against control: wh furrow 0.589, yes/no raise 0.618, negation furrow (whole clip) 0.517.

**Why the brows are small.** The distributions are skewed: wh browDownLeft runs −0.008 / +0.006 / **+0.119** at the 25th/50th/75th percentiles; yes/no browOuterUpRight −0.051 / +0.059 / **+0.246**. English questions in How2Sign's instructional monologue are often rhetorical or signed without the marker, and MediaPipe reads brows weakly. The median is the declared value; the upper quartile is a rater-arm candidate.

**Jitter reference** (head yaw after the renderer's own head filter, Savitzky–Golay 5/2, |second difference| in °/frame²): median clip p95 0.68, median clip maximum 1.28, **median maximum inside real headshakes 1.77** (25th pct. 1.25).

## 2. Design

**Where it runs.** Last, after composition and every round-20 option (low-pass, finger filter, arm scale, left-arm hold), on the finished clock. It changes only the `face` brow coefficients and `head_rotation`, on their valid frames. The clock, every other channel, validity, observation and confidence are kept; a sentence with no marker returns the input state object itself.

**English → scope** (`english_scopes`). Tokens are exactly `compositional.normalise`'s (tested), so they line up with the selection's rows.

- **Negation triggers:** not, never, no, none, nothing, nobody, cannot, and any token ending in n't (can't, won't, don't, isn't, ...). The scope runs from the trigger to the end of its clause (Neidle et al.: the headshake spreads over the c-command domain; without manual NOT it must cover the VP). A clause ends at `, ; : . ? !` followed by a space, before *but, because, although, though, while, whereas, unless, until, since, so, if*, and before *and/or* followed by a subject pronoun. Punctuation glued to a letter separates nothing ("it?s" is How2Sign's encoding of an apostrophe; "3,000").
- **wh:** a sentence ending in `?` that holds a wh-word (contracted forms included: what's, where's) and does not open with an auxiliary after discourse openers. "Do you know where it is?" is yes/no. Scope: the whole question.
- **yes/no:** any other sentence ending in `?` ("Okay?" included). Scope: the whole question.
- **Topic: not drawn.** English has no defensible surface trigger: ASL topics come from fronting and left dislocation that English rarely shows, and "as for" is too rare to matter.

**Scope → plan words** (`plan_scopes`). The plan words are aligned in order with the selection's kept rows (a mismatch raises). A marker covers every plan word whose tokens meet its scope. The negated verb is often the only word left: in "I don't like coffee" the trigger *don't* is dropped by the selection and the shake covers *like coffee*. A negation with no kept word in its scope takes the nearest kept word after the trigger in its sentence, else before; a question with no kept word is not drawn. Both cases are recorded.

**Words → frames** (`frame_markers`). The composition's frame plan (`lead`, `cores`, `gaps`, `trail`; `composition_v2.frame_labels`) gives each word's core frames, under any shown order (`/shuffled`). A marker spans its first covered core's first frame to its last covered core's last frame. A plan that does not describe the state's frames raises.

**Drawing** (`draw`, `apply_drawn`):

- **Brows:** each marker's measured deltas (raw coefficient units), with raised-cosine ramps of 0.2 s before and after the span (the anticipatory brow, Schlenker & Lamberton; a literature value, not measured). Where markers overlap, later markers are drawn over earlier ones: negation, then wh, then yes/no. So "Don't you like it?" gets the shake with raised brows.
- **Headshake:** yaw = 6.03° × envelope × sin(2π · 1.20 Hz · (t − start)), quarter-cycle raised-cosine ramps at both ends, so the first extremum already has the full amplitude. It starts 0.05 s before the first covered core and runs to the span's end. It lasts at least 0.75 s plus a half cycle (1.17 s), lengthened forward and then backward inside the clip.
- **Yes/no tilt:** pitch −1.39° under the brow envelope.
- **Head rotations** are left-multiplied in the camera frame (yaw about its vertical axis, pitch about its horizontal axis); a test checks that the project's own angle reader returns exactly the added yaw and pitch.

**The renderer's face baseline.** `render_avatar.py` subtracts each coefficient's clip median by default. That erases any marker covering over half the clip, and a question covers all of it. `nmm_layer.brow_baseline` gives the composed face's brow medians before the layer, and `render_avatar.py --face-baseline-file FILE` uses them for those coefficients (off by default; when on, the file's SHA-256 joins the render options and so the settings hash). Frames outside the markers then render exactly as before (tested).

**The head calming and the fixed frame are respected.** The added motion is 1.2 Hz, far below the renderer's 6 Hz shake band.
- The renderer's Savitzky–Golay head filter keeps all of its range (1.000).
- Its high-frequency share is 0.07%.
- The renderer's own shake measure (`rotation_jitter_degrees`, RMS distance from the 6 Hz low-pass) rises by 0.028° on a still head. This is the envelope's quarter-cycle edges, not noise, and it is under half of the 0.070° that real heads show as the avatar draws them (`reports/avatar_render_fixes.json`). Half-cycle ramps would cut it to 0.007°, but they shorten the first extremum in a short sentence.
- Its peak frame-to-frame acceleration, after the renderer's head filter, is 1.18°/frame². That is under the real median of 1.77 inside headshakes and under their 25th percentile, 1.25.

Nothing touches the camera or the frame.

**Options.**

- `round15_compose_eval.py run --nmm` (round-20 group; `ROUND20_DEFAULTS["nmm"] = False`): drawn on the main forms, `@predicted` and the reordered `/shuffled` (its words keep their markers wherever they are shown); the other controls (mismatched words, a re-chained shuffle) carry no markers, because their words are not their sentence's in order. The settings record `round20.nmm` (version and every parameter) only when on. It is refused with `--vocabulary-extra-file`, whose extra words follow the selection. `round20_compare.py` counts `nmm` as a pairing and generation setting, so a report with the layer is never paired with one without it unless the difference is declared.
- **`rc_translate.py translate --nmm`** (on main since 8ca5a78; wired 2026-12-21; off by default):
  - **Where:** `apply_nmm(state, frame_plan, text, plan["selection"], plan["entries"])` runs once after composition, so it covers both the single-draw and the `draw_consensus` branch, and before the state is saved.
  - **Baseline file:** a sentence with a marker gets `<state>.face_baseline.json` (written once; checked for overwrite before anything is written). `render()` passes it as `--face-baseline-file`. The full settings hash that the render must report is recomputed with that file's hash, through `render_avatar.render_options_for`, the same function `render_avatar.py`'s `main` uses.
  - **Refused:** with `--from-state`, which has no text.
  - **Record:** `nmm` holds the version, the parameters' SHA-256, the markers, the peak yaw and pitch, and the baseline file's path, hash and medians. `output_recipe` holds the configuration's hash and the layer's settings, with `output_recipe_sha256` beside it. The layer also adds a warning that the state is not the official export's. Without `--nmm`, none of these fields exist.
  - **The word-generation recipe (`generation_recipe`) is deliberately unchanged.** It names the local word cache's folder, and the words do not depend on the layer, so adding it there would only split the cache.
  - **Pins:** `render_avatar.py` and `retarget.py` changed, so the avatar code digest moved from `ef63c87a…` to `5ea19db3…` in `configs/rc0/official.json` and the three W5 candidates. `OFFICIAL_CONFIG_SHA256` moved from `a33d5515…` to `96aecc9e…`; nothing else in the official configuration changed. The import closure (`AVATAR_IMPORTS`) and the settings core (`f66db03e…`) are unchanged.
  - **Verify:** `rc_translate.py verify --count 20` gives 20/20 on words, frames and SHA-256.

## 3. What the automatic instruments can and cannot say

- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`, every BLEU and likelihood read) reads `data.keypoints2d.from_state`: shoulders, elbows, wrists and 21 points per hand, by forward kinematics of the body and hand channels. **Faces are left out by design** ("2D face landmarks and blendshapes have no common space"), and the head is not among the 48 points. With the layer on, its input is byte-identical (`test_v1_input_is_unchanged`). So v1 can say nothing about the layer, and BLEU and likelihood can't move. No v1 sanity read was run on the 50 sentences: it would read identical inputs.
- **The sign recognisers (v2 spotting, v3d)** train by default on `body,left_hand,right_hand,head_rotation,face` (`train_sign_recognizer.py`), with the face dropped at random 20% of the time so the hands carry the decision. They can move a little. They are word spotters trained on isolated signs, though, and a sentence-level marker is not what they score. A change there is not evidence either way.
- **The grammar detectors** (`grammar_motion.nmm`) will find the drawn markers, because the layer was built from their measurements. That is circular, so it is not evidence.
- **What would be evidence:** blind recovery by Deaf raters (section 6). The release bar already requires negation to be recovered, with false alarms reported.

## 4. Known limits

- English order: the markers scope English-order signing, the only order the composition makes. The predicate the shake spans is the English predicate.
- The brows are at the median of English-triggered sentences and barely move on the avatar. The avatar's yes/no raise is about 0.04–0.06 of a full brow-up pose unit.
- How2Sign is interpreted instructional monologue; its questions are often rhetorical. ASLLRP's annotated non-manuals (DAI 2) could replace the onset proxy with real sign-aligned onsets.
- The headshake is one fixed waveform at one amplitude. Real shakes vary (7–30° peak to peak, 5th–95th pct.), and negation strength isn't modelled.
- Rhetorical questions, conditionals, topics, role shift and mouth morphemes are not drawn.

## 5. Tests

`tests/test_nmm_layer.py` (89 tests) and `tests/test_nmm_compose_eval.py` (2: the end-to-end composition run with and without `--nmm`, and its refusal), all passing under `-W error`. `tests/test_rc_translate_nmm.py` (9) covers the release candidate path:
- without `--nmm` no field changes and the official export is still reproduced bit for bit;
- with it, only the face and head channels move, and the record, output recipe and warning are written;
- a face without brows moves only the head and writes no baseline file;
- a sentence without markers gives the same state;
- the consensus branch is marked too;
- `--from-state` is refused;
- with and without the layer, the render gets the baseline file (or none) and the full settings check passes against what `render_avatar.py` computes for those options.

- **Trigger parsing and scope:** a golden table of 29 sentences (negation, clause ends, wh, yes/no, mixed, How2Sign's "it?s", digits, non-triggers such as *know* and *nothingness*); every trigger (13 spellings, curly apostrophe included); tokens equal `normalise`'s.
- **Scope to words and frames:** plan words, the nearest-word fallback, refusal of misaligned words, frame spans under the plan and under a shuffled order, refusal of a plan that does not describe the state.
- **Untouched:** the clock and every channel but face and head are the same objects; marks are the same objects; only brow coefficients move; values outside the markers' windows are bit-exact; invalid head frames stay invalid and zero.
- **Default unchanged:** `ROUND20_DEFAULTS["nmm"]` is False, no settings record when off, `render_round20` returns the composed state object itself without the option or without text, and the renderer's `face_weights` with an empty fixed baseline is identical.
- **Kinematics within the measured real range:** the parameters equal `kinematics_from_measurement(reports/nmm_kinematics.json)`; the project's detector finds exactly one headshake in the drawn motion, with peak-to-peak and frequency inside the real negated sentences' interquartile range; brows and tilt equal the measured displacement; the angle reader returns the added yaw and pitch.
- **End to end:** a D20-fixture composition run with `--nmm` gives every form the same likelihood, hypotheses, plans and frames as without it (the hands are untouched); its settings differ only by `round20.nmm`; `round20_compare` refuses to pair the two unless the difference is declared.
- **No jitter:** on a still head and on a jittered one, the renderer's 6 Hz shake measure rises by at most 0.03° and under half of real heads' 0.070°. The high-frequency share stays under 1%. The peak acceleration is below the real median inside headshakes. The renderer's head filter keeps at least 95% of the shake.
- **Fair rendering:** a state rendered with its own baseline file draws exactly the default. The renderer's pinned option list (`test_avatar_fixes.py`) now names `--face-baseline-file`.
- **Mutants:** 23 source mutants, each a one-place edit loaded from the mutated source. They cover removing each trigger word and the n't rule; the scope starting at the sentence, ending at the trigger or running to the sentence end; dropping punctuation, break-word or coordinator clause ends; punctuation needing no space; the wh rule ignoring the auxiliary or reading only the first word; no contracted wh-words; yes/no needing an auxiliary; openers kept; no nearest-word fallback; frames ending one early; the order ignored. **All 23 are killed** by the golden tables.
- **Suite:** the full suite under `-W error`, after merging main (RC0) and wiring `rc_translate --nmm`: **8,445 passed, 1 skipped, 0 failed** (44 min). Before the merge it was 8,107 passed, 1 skipped. The affected files (`test_rc_translate`, `test_rc_translate_nmm`, `test_nmm_layer`, `test_nmm_compose_eval`, `test_avatar_fixes`, `test_avatar_retarget`) give 271 passed on their own.

## 6. How Deaf raters would judge it: a proposed rater arm

Proposed only; the owner and the review board decide. It changes nothing in the release bar or the declared rater design.

- **Question:** does the layer make negation and question type recoverable from the avatar, without false alarms?
- **Arms,** same sentences and same composed manual signing, rendered at predicted timing:
  - A: the layer off;
  - B: the layer at the measured medians (this report);
  - C: the layer with brows at the marker sentences' upper quartile (wh browDown about +0.12, yes/no browOuterUp about +0.25), the headshake unchanged.

  A against B isolates the layer; B against C asks whether the brows are too weak to see. Every arm is rendered with `--face-baseline-file`, with A's own medians, which draws exactly the default (tested). So the arms differ only in their states.
- **Sentences:** non-rater D20 sentences and new everyday sentences, balanced: one third negated, one third questions (half wh, half yes/no), one third plain declaratives as false-alarm controls. Fixed before any render.
- **Task, answered blind** before any options are shown (the main sheet's order rule):
  1. Is this a statement, a yes/no question or a wh-question?
  2. Is it negated?
  3. Optionally, a naturalness rating of the face and head (1–5).
- **Design:** each rater sees each sentence in one arm only (Latin square across raters), so no rater sees the same manual signing twice.
- **Reads, report only:**
  - negation recall and false-alarm rate per arm (Wilson intervals; the release bar's own definitions);
  - sentence-type accuracy against chance (1/3);
  - B − A and C − B, paired by sentence, two-way cluster bootstrap over sentences and raters.
- **Size:** about 36 sentences × 3 arms, 8 raters, 2 per group, the pilot's structure. At 12 sentences per arm per rater, ±10 points on a recall difference needs about 300 paired ratings, which this gives.
- **Who:** Deaf raters, as the release bar requires; hearing interpreters' results are reported apart, if the protocol amendment allows them at all.

## 7. Renders

Six sentences, none from How2Sign test, C20, the reserve or the rater draw. Four are new, and two are RC0 demo rows: `new-2` (new) and `d20-6` (a D20 val non-rater row). Composed by `rc_translate.py translate --no-render` (official configuration, branch `integration-post-w5`), then the layer, then rendered before (renderer defaults) and after (`--face-baseline-file`), at 768 px, Blender headless, `nice`, one at a time.

| id | Sentence | Source | Marker: words (frames) | Frames | Peak added yaw / pitch | `INDEX.json` sha256 |
|---|---|---|---|---|---|---|
| s1 | I don't like coffee. | new | negation: like, coffee (0–32) | 33 | 6.03° / 0.00° | `fb2a8ca6…` |
| s2 | She never eats meat. | new | negation: never, eat, meat (10–32) | 33 | 6.03° / 0.00° | `ef0c582c…` |
| s3 | Where can I buy a train ticket? | RC0 `new-2` | wh: where, can, buy, train, ticket (0–59) | 60 | 0.00° / 0.00° | `db8483d4…` |
| s4 | So what are the things that plants really needs? | RC0 `d20-6` (D20 val, c01, non-rater) | wh: what, thing, that, really (0–77) | 78 | 0.00° / 0.00° | `d1652cc9…` |
| s5 | Do you like music? | new | yes/no: like, music (0–32) | 33 | 0.00° / 1.39° | `120c861b…` |
| s6 | Is it raining today? | new | yes/no: rain, today (0–32) | 33 | 0.00° / 1.39° | `d4a0d2c2…` |

- None of the six normalised texts is in the rater draw's 260 (checked against `rater-read-1`'s index, sha `1fec2287…`). s3 and s4 are byte-identical to RC0's stored `new-2` and `d20-6` states (sha256 `219ed4a4…`, `f0d8af01…`); s3's *ticket* was generated on CPU, sample 13, as in RC0.
- All 12 renders passed the renderer's acceptance. Before renders share one settings hash (`07be3684…`); each after render's hash differs only by its baseline file. Default rendering of a before state draws exactly what its own baseline file would (tested), so the pairs differ only in their states. The renders ran on this branch's working tree before the commit; the render code digest in each `verification.json` is that tree's.
- After the renders, overlapping headshake windows were made to merge (a two-clause case none of the six has). All six after-states were recomputed with the committed code and are byte-identical to the rendered ones.
- **What shows.** The headshake is plain: in `docs/figures/nmm/s1-head.png` and `s2-head.png` (top: before, bottom: after, at the shake's extremes) the head turns about 6° each way. The yes/no tilt (1.4°) is slight. On the renderer's face units, the yes/no brow-up weight rises by up to 0.05–0.07 of a full pose unit (s5) and the furrow by 0.006 (s1, s3), which can barely be seen. This is the section 1 finding, drawn.
- The sentences are 1.4–3.3 s at predicted timing, so a 1.17 s headshake covers most of a short sentence: s2's shake was lengthened backward from *never* to fit the clip.

**Measurement on R2:** `…/round20/nmm/measurement/nmm_kinematics.json` (sha256 `f8fce396…`, the committed summary) and `nmm_clips.jsonl` (`ca835ab5…`, per-clip rows).

**R2, write-once:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/nmm/<id>/`. Each holds `before/` and `after/` (the full render folders: video, PNG frames, bundle, verification, logs), both states, the rc record, `nmm.json` (the layer's record) and `brow_baseline.json`, with an `INDEX.json` of bytes and SHA-256. **Kept locally:** four-frame contact sheets in `docs/figures/nmm/`.
