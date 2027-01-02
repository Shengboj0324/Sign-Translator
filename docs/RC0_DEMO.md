# RC0 demo set

*Six parts: the eight official-form demos rendered on 2026-12-21; the RC0 demo v1, ten sentences rendered on
2026-12-23 with the official configuration and the meaning guard; the RC0 demo v2, the same ten sentences rendered on
2026-12-24 with the official configuration, the finger filter, the timed vocabulary fixes and the meaning guard; the
RC0 demo v3, the same ten plus two, rendered on 2026-12-25 with the timing floor and cap added; the RC0 demo v4, the
same ten rendered on 2026-12-26 with the modality mapping added; and the RC0 demo v6, the same ten rendered on 2027-01-01
with RC0 as it now ships (`--config rc0`, the default since 2026-12-30: candidate v6, which adds lever L for vocabulary
misses (candidate v5) and the left-margin freeze FL0.1). No demo was rendered with candidate v5, which was RC0 from
2026-12-29 to 2026-12-30.*

There are eight sentences, rendered with the official configuration (`configs/rc0/official.json`, its earlier file `a2542a1a…`, before the pins were added) at commit 4ec2730.
The machine-readable set is `configs/rc0/demo_set.json`, and the tool is `scripts/rc0_demo.py`.

## The rule, fixed before any demo render

- **Six How2Sign val sentences from D20.** They are drawn by `random.Random(20270103).sample` from D20's rows, after
  excluding:
  - the rater draw's 260 rows, by clip and by normalised text;
  - the README's six demo sentences;
  - sentences outside 4–10 tokens;
  - sentences in which the vocabulary selects no word.

  That leaves 70 eligible rows. The draw was not chosen by score or by how a render looked.
- **Two new everyday sentences,** written for this set before anything was rendered.

## Why each sentence is allowed

- **D20 rows.** D20 was drawn only from How2Sign **val**, signer groups c01, c03 and c05
  (`round20_lib.validation_pool`). So no row is How2Sign test or signer c00. C20 and the reserve were drawn after D20,
  without D20's clips or texts (`round20_lib.draw_sets`), so no D20 row is in either. Each chosen row is outside the
  rater draw, by clip and by text. Neither C20's list nor the reserve was opened.
- **New sentences.** They come from no corpus, so they are in no test partition, C20 or reserve. Their text matches no
  D20 sentence and no rater-draw row; that is checked in `rc0_demo.py select`.

| id | Sentence | Source | Words signed (* generated on this Mac) | Dropped | Seconds |
|---|---|---|---|---|---|
| d20-1 | I recommend maybe use a clip. | D20, c01 | recommend, maybe, use | i, clip | 2.125 |
| d20-2 | It grows in nice close bunches. | D20, c05 | grow, in, nice, close | it, bunches | 2.125 |
| d20-3 | Make believe you have a jump rope." | D20, c01 | make, jump, rope | believe, you | 2.5 |
| d20-4 | So, you get that look there. | D20, c03 | get, that, look, there | so, you | 2.125 |
| d20-5 | You can find it almost anywhere. | D20, c03 | can, find | you, it, almost, anywhere | 2.125 |
| d20-6 | So what are the things that plants really needs? | D20, c01 | what, thing, that, really | so, plants, needs | 3.25 |
| new-1 | Thank you for helping me today. | new | thank you, for, help, today | me | 2.125 |
| new-2 | Where can I buy a train ticket? | new | where, can, buy, train, ticket* | i | 2.5 |

Stop words ("a", "the", "have" and so on) are dropped by design and aren't listed. The D20 sentences are How2Sign's own
text, quoted as they are stored, stray quote mark included. Every render passed the renderer's acceptance and mirror
checks.

All eight renders show the same problems. Words come in English order, pronouns are missing, and wrists move fast. "You
can find it almost anywhere." keeps only two signs. These are the failure modes in [`MODEL_CARD.md`](MODEL_CARD.md)
section 6, and the set wasn't chosen to hide them.

## Where the outputs are

- **R2, write-once:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/rc0-demo/`. Each `<id>/` holds the video, the
  composed state, the record and the full render folder (PNG frames, bundle, verification, logs), with an `INDEX.json`
  of bytes and SHA-256. `INDEX.json` at the prefix lists the set (sha `7f6588af…`, 566 objects).
- **In the repository:** only small contact sheets (four frames each), in `docs/figures/rc0-demo/`. These are rendered
  avatar images, with no video of a real person.

## Which code made the stored records

| Commit | What it is | Code digest (`provenance.code_digest`) | Render code digest |
|---|---|---|---|
| `4ec2730` | Rendered the demo; every stored record names it, clean | `07977272…` | `5c77d1e4…` |
| `1b8c398` | Reviewed; differs by one docstring line | `a7f4209e…` | `86d75b75…` |
| `ce243d1` | Review fixes: checks and pins only | `4427a30d…` | `9bbc23e7…` |

**Why `4ec2730` and `1b8c398` differ.** The only change is one docstring line in `scripts/round20_word_cache.py`
(`sample_entry`), so that a source-scan test passes:

```
-    ``rc_translate.py`` for an entry no stored cache holds."""
+    the release candidate entry point (scripts/rc_*.py) for an entry no stored cache holds."""
```

**After the review fixes.** `ce243d1` adds checks and pins only. `official.json` gained pin fields, so its file hash in
the stored records (`a2542a1a…`) is the earlier file's. At `ce243d1`, all eight demo states were recomposed with
`--no-render`, and all eight have the stored SHA-256. *ticket* was generated again on CPU under the new cache key and came
out identical.

**The stored note.** `…/rc0-demo/NOTE-2026-12-21-commits.json` (sha `da466220…`) records this, written once next to
`INDEX.json`, which is unchanged.

**The CPU-generated word.** *ticket*, generated on the Mac at `4ec2730` (sample 13, sha `518079b0…`), is archived with its
row and recipe under `…/rc0-demo/new-2/generated-words/` (written once, with its own `INDEX.json`).

**Timing.** Each sentence took 20–26 s end to end on the Mac, one at a time under `nice`. The one uncached word,
*ticket*, took 39 s to generate on CPU on the first run, and was cached for the second.

# RC0 demo v1: the official configuration with the meaning guard (rendered 2026-12-23)

*Kept as rendered. Since 2026-12-24 RC0 is candidate v2 (RC0 demo v2, at the end of this page); this section describes
RC0 as it was on 2026-12-23, and its official renders are the "official" side of demo v2's pairs.*

**What RC0 is.** RC0 is the official configuration (`configs/rc0/official.json`) run with `--meaning-guard`. The
stacked candidate (official + finger filter + vocabulary fixes + NMM layer, `--config rc0-candidate`) is not RC0: the
stacked read's stored verdict, pinned in the code, did not adopt it, because the stacked form failed the declared
wrist-speed guard (model card, section 5). So there are no official-against-candidate pairs. A preflight run of
`--config rc0-candidate` before the renders printed that it is not switched on and fell back to the official
configuration, as designed.

Each sentence was rendered twice:
- **RC0** (`official/`): the official configuration with `--meaning-guard`. This is what RC0 ships.
- **NMM illustration** (`nmm-illustration/`): the same, plus `--nmm` (a negation headshake and lowered brows, the wh
  furrow, the yes/no raise). **This is not RC0 and has not been evaluated.** No automatic reader reads head or face
  channels, and no person has judged them. It shows what the layer draws, nothing more. Its composed motion equals
  RC0's in every channel except head rotation and face (checked on all ten states); where the layer draws no marker
  (v1-06 to v1-10) the two states are identical.

## Which sentences may be shown

- **Only sentences written for this demo** (2026-12-23), plus *Where can I buy a train ticket?* from the set above
  (`new-2`). None comes from a corpus.
- **Not used:** the rater draw's 260 sentences, D20, C20, the reserve, and the stacked read's FLORES sentences. The six
  D20 sentences above are not reused.
- **Checked by `rc0_demo.py check-texts`**, by normalised text (`round20_lib.text_key`). It fails closed if any demo
  sentence matches a caption in How2Sign's train, val or test CSVs, original and re-aligned, for every signer. That
  covers D20, C20, the reserve and the rater draw without opening their lists. It also fails on any 2M-Flores-ASL /
  FLORES-200 sentence, dev (the stacked read's source) and devtest. It prints only match or no match per id.
- **Outcome: no match for all ten** (v1-01 to v1-10; exit 0), run on R2 when the sentences were written (2026-12-23) and
  again just before the renders.
- **Chosen to show what RC0 does and fails to do**: negation, questions, numbers, and failure and incomplete cases,
  including ones the meaning guard does not catch. The sentences were fixed before any render, and none was dropped
  after rendering.

## The ten sentences, as rendered

Words are the signs in the video, in order. The guard column is the line each run printed beside its video; the
record (`avatar.json`) holds the same verdict and the full trace (`avatar.meaning_trace.json`). *Generated* marks a word
no stored cache held, generated on the Mac's CPU on first use.

| id | Sentence | RC0 words | RC0 meaning guard | NMM illustration (not evaluated) | Caption |
|---|---|---|---|---|---|
| v1-01 | I don't have any money. | ANY MONEY | **INCOMPLETE**: negation *don't* missing | headshake over ANY MONEY; guard: COMPLETE | **Failure, flagged.** The video says "any money": the negation is lost and the guard says so. In the illustration the guard counts the headshake as carrying the negation; nobody has checked that a signer reads it that way |
| v1-02 | Please don't touch the stove. | PLEASE TOUCH | **INCOMPLETE**: negation *don't* missing | headshake over TOUCH; guard: COMPLETE | **Failure, flagged.** Without the guard the video would read as the opposite request. *stove* is not in the vocabulary and is dropped |
| v1-03 | She can't come to the party tonight. | SHE COME PARTY TONIGHT | **INCOMPLETE**: negation *can't* missing; modality *can't* missing | headshake over COME PARTY TONIGHT; guard: INCOMPLETE (modality *can't* missing; negation uncertain) | **Failure, flagged.** The video says she comes. Neither arm signs the ability modal |
| v1-04 | Where can I buy a train ticket? | WHERE CAN BUY TRAIN TICKET (*ticket* generated) | COMPLETE | wh brows over the sentence; guard: COMPLETE | Every content word signed, in English order. *I* dropped. RC0 has no question face; WHERE alone marks the question |
| v1-05 | Is the store open on Sunday? | STORE OPEN ON SUNDAY (*Sunday* generated) | COMPLETE | yes/no raise over the sentence; guard: COMPLETE | **Failure the guard does not flag.** RC0 has no manual or facial question marking, so the video reads as a statement. The guard traces the yes/no question as missing but does not count questions as critical |
| v1-06 | I need 3 apples. | APPLE (*apple* generated) | **INCOMPLETE**: number *3* missing | no marker drawn (same motion as RC0); guard: INCOMPLETE (number *3* missing) | **Failure, flagged.** One sign is left; *need* and *3* are dropped |
| v1-07 | The bus leaves at 7 o'clock. | BUS LEAVE (*bus* generated) | **INCOMPLETE**: number *7* missing; unit *o'clock* missing | no marker drawn (same motion as RC0); guard: the same | **Failure, flagged.** The time is lost |
| v1-08 | We will have to wait for an hour. | WE WAIT FOR HOUR | **INCOMPLETE**: modality *have to* missing | no marker drawn (same motion as RC0); guard: the same | **Failure, flagged.** The obligation is lost (*have to* is all stop words); *will* is dropped too, traced but not critical |
| v1-09 | Why don't you sit down? | WHY SIT DOWN | COMPLETE | no marker drawn (same motion as RC0); guard: COMPLETE | **Failure the guard does not flag.** A suggestion becomes WHY SIT DOWN, which can read as asking for a reason. The guard traces the suggestion as uncertain, not critical. (The unshipped candidate signed NOT here, a different error) |
| v1-10 | My brother lives in Chicago. | MY BROTHER LIVE IN (*brother* generated) | COMPLETE | no marker drawn (same motion as RC0); guard: COMPLETE | **Failure the guard does not flag.** *Chicago* is dropped: names are traced but not critical, and nothing is fingerspelled |

**Summary.** The RC0 guard flagged 6 of 10 sentences incomplete (v1-01, -02, -03, -06, -07, -08), each naming the lost
negation, modal or number. Three sentences lost meaning without a flag (v1-05, -09, -10). Only v1-04 keeps every content
word except the pronoun. All 20 renders passed the renderer's acceptance and mirror checks and were rendered from a clean
tree at commit `a589130`.

**Meaning trace v2 (2026-12-23, plans only, nothing re-rendered).** The three unflagged losses led to version 2 of the
meaning trace (`signtranslator/planning/meaning_trace.py`, opt-in with `--meaning-guard v2`; RC0 still runs v1 until
v2 is reviewed). It makes questions, suggestions and names critical. Re-traced from the stored records' plans
(`scripts/meaning_trace_rc0_demo.py`, `reports/meaning_trace_v2_rc0_demo.json`):

- **v1-05**: INCOMPLETE, the yes/no question is missing (no question marker without `--nmm`). In the NMM illustration
  the yes/no raise carries it, so that arm is complete.
- **v1-09**: INCOMPLETE in both arms. The suggestion is signed as WHY SIT DOWN, the literal reading.
- **v1-10**: INCOMPLETE in both arms. *Chicago* is missing.
- **The other seven**: verdicts unchanged. v1-04 stays complete, because WHERE carries the wh-question.

**What these videos can and cannot show.** They show what the plan carries and what the guard reports. They cannot show
whether a signer understands any of them: **no Deaf reader has seen them**, and none of these sentences has been read by
any automatic instrument either. Words come in English order, pronouns are mostly dropped, and wrists move fast. The
failure cases are shown on purpose and must not be dropped from any published set. The renderer has no caption card,
so the incomplete label is in the record and the printed line, not in the video.

## Where the outputs are

- **R2, write-once:** `renders/rc0-demo-v1/`. Each `<id>/official/` and `<id>/nmm-illustration/` holds the video
  (`avatar.mp4`), the record (`avatar.json`), the meaning trace, the composed state, the render folder (PNG frames,
  bundle, verification, mirror probe, re-render, Blender logs), a four-frame contact sheet (`preview.png`), the run's
  printed output (`stdout.txt`, with the meaning-guard line) and its stderr, with an `INDEX.json` of bytes and SHA-256.
  `renders/rc0-demo-v1/INDEX.json` (sha `d0a0aedd…`) lists all 20 items with their label, meaning-guard verdict,
  words, hashes and sizes: 1,337 objects, 985,270,545 bytes in all, each re-read after writing.
  `renders/rc0-demo-v1/tools/` holds the render and upload scripts, the render log, the check-texts outcome and the
  preflight's output.
- **Not in git:** no video, frame or state. Local copies are in `~/sign-translator-demos/rc0-demo-v1/`.

## Render commands (as run, 2026-12-23)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-demo-v1      # local; keep at least 40 GB free (rc0_demo.MIN_FREE_GB)
RC="nice -n 10 python scripts/rc_translate.py translate"

python scripts/rc0_demo.py check-texts        # must print "no match" for all ten
# preflight: the candidate alias must fall back to the official configuration (state only)
$RC "I don't have any money." --config rc0-candidate --no-render --state-out "$DEMO/preflight/s.state.npz"

demo() {   # demo ID "SENTENCE": RC0, then the NMM illustration
  $RC "$2" --config rc0-official --meaning-guard       --out "$DEMO/$1/official/avatar.mp4" --keep-frames
  $RC "$2" --config rc0-official --meaning-guard --nmm --out "$DEMO/$1/nmm-illustration/avatar.mp4" --keep-frames
}
demo v1-01 "I don't have any money."
demo v1-02 "Please don't touch the stove."
demo v1-03 "She can't come to the party tonight."
demo v1-04 "Where can I buy a train ticket?"
demo v1-05 "Is the store open on Sunday?"
demo v1-06 "I need 3 apples."
demo v1-07 "The bus leaves at 7 o'clock."
demo v1-08 "We will have to wait for an hour."
demo v1-09 "Why don't you sit down?"
demo v1-10 "My brother lives in Chicago."
```

Each run prints the record's path and then `<video>\tmeaning: <verdict>`. A render took 18–26 s with every word stored;
the first use of each uncached word (*ticket*, *Sunday*, *apple*, *bus*, *brother*) added about 25–50 s of CPU
generation.

**Render noise between runs.** Where the two arms' states are identical (v1-06 to v1-10), the two videos are not
byte-identical: on v1-06 every one of the 33 PNG frames differs, by at most 34 of 255 in a pixel and 0.13 on average.
Each render's own re-render check (same process) passed, so the difference is between separate Blender runs of the same
state and settings. A video's SHA-256 identifies that render, not the motion; compare states by their SHA-256.

# RC0 demo v2: RC0 as it shipped on 2026-12-24

*Kept as rendered. Since 2026-12-25 RC0 is candidate v3 (RC0 demo v3, at the end of this page), which changes only the
lengths; this section describes RC0 as it was on 2026-12-24, and its renders are the "v2" side of demo v3's pairs.*

**What RC0 was.** RC0 was candidate v2 (`configs/rc0/candidate_v2.json`), the default of `rc_translate.py`
(`--config rc0`): the official configuration, every pin unchanged, plus
- the **finger filter** (5 Hz, 4th-order low-pass on the finger channels only);
- the **vocabulary fixes**: contractions (*don't* is signed with NOT), digits (*3* is signed THREE) on the recognition
  gate's targets, and the 17 words the gate admitted, with **each added sign given its own time** (the sentence is
  lengthened so that it is never denser than the official form and no official sign loses frames);
- the **meaning guard** (version 1 by default; version 2 with `--meaning-guard v2`).

It switches on only because the declared timed vocabulary read adopted this form against the official one (model card,
section 5). The configuration checks that stored verdict, pinned in the code, on every run; without it, `rc0` falls back to
the official configuration with the meaning guard, which is what RC0 demo v1 shows. The official configuration stays
reachable as `--config rc0-official`. No face or head layer is included.

**Same sentences, same checks.** The ten sentences are RC0 demo v1's, rendered with the same avatar settings (768 px,
EEVEE). `rc0_demo.py check-texts` printed "no match" for all ten again on 2026-12-24, and a preflight run with
`--require-switch` confirmed the switch is on before any render. Every render was made from a clean tree, passed the
renderer's acceptance and mirror checks, and records the stored verdict it was switched on by.

## The ten sentences, RC0 demo v1 (official) against RC0 demo v2

Frames are at 24 fps. Guard v1 is the line each v2 run printed beside its video; guard v2 is the same plan traced with
`--meaning-guard v2` (state only, no render: its state is the rendered state, bit for bit).

| id | Sentence | Official words (v1 demo) | RC0 v2 words | Frames, official → v2 | v2, guard v1 | v2, guard v2 |
|---|---|---|---|---|---|---|
| v1-01 | I don't have any money. | ANY MONEY | NOT ANY MONEY | 42 → 63 | COMPLETE | COMPLETE |
| v1-02 | Please don't touch the stove. | PLEASE TOUCH | PLEASE NOT TOUCH | 42 → 68 | COMPLETE | COMPLETE |
| v1-03 | She can't come to the party tonight. | SHE COME PARTY TONIGHT | SHE NOT COME PARTY TONIGHT | 60 → 75 | **INCOMPLETE**: modality *can't* missing; negation *can't* uncertain | the same |
| v1-04 | Where can I buy a train ticket? | WHERE CAN BUY TRAIN TICKET | the same | 60 → 60 | COMPLETE | COMPLETE |
| v1-05 | Is the store open on Sunday? | STORE OPEN ON SUNDAY | the same | 51 → 51 | COMPLETE | **INCOMPLETE**: yes/no question missing |
| v1-06 | I need 3 apples. | APPLE | THREE APPLE | 33 → 76 | COMPLETE | COMPLETE |
| v1-07 | The bus leaves at 7 o'clock. | BUS LEAVE | BUS LEAVE SEVEN | 51 → 77 | **INCOMPLETE**: unit *o'clock* missing | the same |
| v1-08 | We will have to wait for an hour. | WE WAIT FOR HOUR | the same | 69 → 69 | **INCOMPLETE**: modality *have to* missing | the same |
| v1-09 | Why don't you sit down? | WHY SIT DOWN | WHY NOT SIT DOWN | 42 → 58 | **INCOMPLETE**: question *why don't you* missing; negation added from *don't* | **INCOMPLETE**: suggestion *why don't you* missing; negation added from *don't* |
| v1-10 | My brother lives in Chicago. | MY BROTHER LIVE IN | the same | 42 → 42 | COMPLETE | **INCOMPLETE**: name *Chicago* missing |

**What changed against RC0 demo v1.**
- **The *n't* negations are now signed as NOT.** In v1-01 and v1-02 the guard finds the negation realized, and the
  sentences are complete. In v1-03 NOT is signed, but *can't* also carries the ability modal, which is still missing, so
  the guard keeps the sentence incomplete and marks the negation uncertain.
- **Digits are signed.** *3* is signed THREE (v1-06) and *7* SEVEN (v1-07); *o'clock* is still lost, and the guard says
  so. In v1-06 *need* is still dropped (it is not a meaning-critical item).
- **The suggestion is now signed with NOT, and flagged.** "Why don't you sit down?" becomes WHY NOT SIT DOWN: the
  contractions fix has no scope. The guard marks it incomplete in both versions (the negation was added; the suggestion is
  not signed as one). In RC0 demo v1 it was WHY SIT DOWN, marked complete by guard v1.
- **Each added sign gets its own time.** Every sentence with an added sign is longer (42 to 63 frames for v1-01, 33 to 76
  for v1-06, where THREE's typical length is large against the one official sign); sentences whose words did not change
  keep the official length. Such expansions can be much larger: on How2Sign training text (18,289 sentences, 2,839
  changed by the fixes) the changed sentences' length ratio has a median of 1.13, a 95th percentile of 1.78, a 99th of
  2.94 and a maximum of 8.0, with 102 (3.6%) more than doubling and 27 more than tripling; the extremes are sentences
  whose official plan is one light sign ("Here's another one.": 25 to 129 frames, 5.4 s; "I don't know.": 25 to 71).
  Whether the added length looks natural is unevaluated; a length cap is a planned follow-up needing its own declared
  test.
- **Where the words did not change** (v1-04, -05, -08, -10), the motion differs from RC0 demo v1's only in the two hands'
  finger channels: the finger filter. That was checked on the stored states (same frames, every other channel equal), and
  the words generated on this Mac (*ticket*, *Sunday*, *brother*) came out the same as in v1.
- **Unchanged failures.** Guard v1 still marks v1-05 (no question marking) and v1-10 (*Chicago* dropped; names are not
  fingerspelled) complete; guard v2 flags both. v1-08 still loses *have to*. Pronouns are mostly dropped.

**Summary.** Guard v1 marks 4 of 10 incomplete (v1-03, -07, -08, -09), against 6 of 10 for RC0 demo v1; guard v2 marks
6 of 10 (adding v1-05 and v1-10). The drop comes from v1-01, v1-02 and v1-06, whose negation or number is now signed.
These are guard verdicts on ten sentences, a demonstration rather than a measurement: the guard is a rule-based check of
the word plan, not a reader, and **no Deaf reader has seen these videos**. No automatic instrument has read these ten
sentences either. Whether a signer reads NOT ANY MONEY as the intended negation is untested.

## Where the outputs are

- **R2, write-once:** `renders/rc0-demo-v2/`. Each `<id>/candidate-v2/` holds the video (`avatar.mp4`), the record
  (`avatar.json`), the meaning trace, the composed state, the render folder (PNG frames, bundle, verification, mirror
  probe, re-render, Blender logs), a four-frame contact sheet (`preview.png`) and the run's printed output, with an
  `INDEX.json` of bytes and SHA-256. Each `<id>/guard-v2/` holds the `--meaning-guard v2` run (state, record, trace, printed
  output). `pairs/<id>.png` puts RC0 demo v1's official contact sheet above v2's for each sentence. `INDEX.json` at the
  prefix lists the ten items with their guard verdicts, words, frames and hashes, and a paired listing of each sentence's
  official render (under `renders/rc0-demo-v1/`) against its v2 render. `tools/` holds the render and upload scripts and
  the render log (which records the check-texts and preflight exits). In all, 885 objects and 626,157,058 bytes; every
  object was re-read after writing and checked against its index.
- **Not in git:** no video, frame or state. Local copies are in `~/sign-translator-demos/rc0-demo-v2/`.

## Render commands (as run, 2026-12-24)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-demo-v2
RC="nice -n 10 python scripts/rc_translate.py translate"

python scripts/rc0_demo.py check-texts        # must print "no match" for all ten
$RC "I don't have any money." --config rc0 --require-switch --no-render --state-out "$DEMO/preflight/s.state.npz"

render_v2() {   # render_v2 ID "SENTENCE": RC0 (guard v1), then guard v2 on the same plan, state only
  $RC "$2" --config rc0 --require-switch --out "$DEMO/$1/candidate-v2/avatar.mp4" --keep-frames
  $RC "$2" --config rc0 --require-switch --meaning-guard v2 --no-render --state-out "$DEMO/$1/guard-v2/s.state.npz"
}
render_v2 v1-01 "I don't have any money."
# ... and so on for v1-02 to v1-10, the sentences in the table above
```

A render took 17–24 s of Blender time; each run took 22–67 s end to end, the longer ones generating an uncached word on
the CPU first (the v2 configuration keeps its own local word cache, so *ticket*, *Sunday*, *apple*, *bus* and *brother*
were generated again).

# RC0 demo v3: RC0 as it shipped on 2026-12-25

**What RC0 was.** RC0 was candidate v3 (`configs/rc0/candidate_v3.json`), the default of `rc_translate.py`
(`--config rc0`): candidate v2 (RC0 demo v2 above), every other setting unchanged, with the **timing floor and cap** in
place of the timed fixes' timing:
- **the cap:** the added signs may lengthen a sentence to at most 1.75 times the official length;
- **the floor:** the sentence is then lengthened until no sign is resampled below 0.365 of its own sign core; a lone sign
  keeps its whole core. The floor overrides the cap.

It switches on only because two declared reads adopted it: the timed vocabulary read (candidate v2's form) and the timing
floor and cap read, which found it non-inferior to candidate v2, not better, on an automatic reader (model card, section
5). The configuration checks both stored verdicts, pinned in the code, on every run. If the second check fails, `rc0` runs
candidate v2 (RC0 demo v2); if the first fails too, the official configuration with the meaning guard; each fallback is
printed and named on the output line.

**Same sentences, same checks, plus two.** The ten sentences are RC0 demo v1's and v2's, rendered with the same avatar
settings (768 px, EEVEE); `rc0_demo.py check-texts` printed "no match" for all ten again on 2026-12-25. Two sentences were
added to show what the rule changes: *tree*, a single sign, and *Here's another one.*, the sentence that the timed fixes
stretched most in the training-text measurement. *Here's another one.* is a How2Sign **training** caption (no evaluation
set), so `check-texts` does not cover it or *tree*. A preflight run with `--require-switch` confirmed both switches were
on before any render. Every render was made from a clean tree (commit `215a2fd`) and records both stored verdicts it was
switched on by. For each sentence, candidate v2's state was also made (`--config rc0-candidate-v2 --no-render`): for the
ten demo sentences it has the same SHA-256 as RC0 demo v2's stored state, and where the floor and cap leaves the length
unchanged, RC0 v3's motion equals it in every channel (only the state's sample id, a label, differs).

## The twelve sentences, RC0 demo v2 against RC0 demo v3

Frames are at 24 fps. The words and the meaning guard's verdicts are RC0 demo v2's for every sentence: the floor and cap
changes lengths only, and the guard reads the word plan.

| id | Sentence | Words signed | Frames: official → v2 → v3 | What the floor and cap did |
|---|---|---|---|---|
| v1-01 | I don't have any money. | NOT ANY MONEY | 42 → 63 → 63 | nothing |
| v1-02 | Please don't touch the stove. | PLEASE NOT TOUCH | 42 → 68 → 68 | nothing |
| v1-03 | She can't come to the party tonight. | SHE NOT COME PARTY TONIGHT | 60 → 75 → 75 | nothing |
| v1-04 | Where can I buy a train ticket? | WHERE CAN BUY TRAIN TICKET | 60 → 60 → **73** | the floor: at the predicted length some signs were resampled below 0.365 of their cores |
| v1-05 | Is the store open on Sunday? | STORE OPEN ON SUNDAY | 51 → 51 → 51 | nothing |
| v1-06 | I need 3 apples. | THREE APPLE | 33 → 76 → **58** | the cap: 1.75 × 33 |
| v1-07 | The bus leaves at 7 o'clock. | BUS LEAVE SEVEN | 51 → 77 → 77 | nothing |
| v1-08 | We will have to wait for an hour. | WE WAIT FOR HOUR | 69 → 69 → 69 | nothing |
| v1-09 | Why don't you sit down? | WHY NOT SIT DOWN | 42 → 58 → 58 | nothing |
| v1-10 | My brother lives in Chicago. | MY BROTHER LIVE IN | 42 → 42 → **58** | the floor, on the official words |
| tree | tree | TREE | 12 → 12 → **25** | the floor: a lone sign keeps its whole core (25 frames) |
| another | Here's another one. | HERE ONE | 25 → 129 → **44** | the cap: 1.75 × 25 (the official plan is ONE alone; the timed fixes had stretched both signs) |

**What changed against RC0 demo v2.**
- **Two stretched sentences are shorter.** "I need 3 apples." loses 18 frames (0.75 s) and "Here's another one." 85
  (3.5 s): the cap. Neither is shorter than 1.75 times its official length.
- **Three sentences are longer.** The floor lengthens "Where can I buy a train ticket?" and "My brother lives in Chicago."
  (whose words the fixes did not change: the floor applies to the official signs too) and the single sign *tree*, from
  half a second to just over one. The automatic reader scores such slower signs slightly lower (model card, section 5);
  no one has judged whether they look better or worse.
- **Seven sentences are unchanged**, in length and in motion.
- **Meaning:** unchanged. Guard v1 marks the same 4 of the 10 demo sentences incomplete (v1-03, -07, -08, -09); guard
  v2's verdicts are RC0 demo v2's.
- **The render checks.** Every render passed the mirror check. Eleven of twelve passed the renderer's acceptance; *tree*
  did not (its forearm group), and neither did the official configuration's earlier 12-frame render of *tree* (stored
  write-once with its record, state, render folder and `verification.json` under `renders/tree-official-v1/`, `INDEX.json`
  sha `8ed6ff6f…`), so this comes from the sign's own motion, not from the new length.

These are twelve sentences, a demonstration rather than a measurement. **No Deaf reader has seen these videos**, no
automatic instrument has read these sentences, and whether the new lengths look natural is unevaluated.

## Where the outputs are

- **R2, write-once:** `renders/rc0-demo-v3/`. Each `<id>/candidate-v3/` holds the video (`avatar.mp4`), the record
  (`avatar.json`, with the official, timed and floored-and-capped frames, each sign's core and floor), the meaning trace,
  the composed state, the render folder (PNG frames, bundle, verification, mirror probe, re-render, Blender logs), a
  four-frame contact sheet (`preview.png`) and the run's printed output, with an `INDEX.json` of bytes and SHA-256. Each
  `<id>/v2-state/` holds candidate v2's state, record and printed output for the same sentence. `pairs/<id>.png` puts
  RC0 demo v2's contact sheet above v3's for the ten sentences RC0 demo v2 rendered. `INDEX.json` at the prefix lists the
  twelve items with their frames, cores and floors, guard verdicts and hashes, and a paired listing of each sentence's
  frames (official, v2, v3) with RC0 demo v2's render where one exists. `tools/` holds the render and upload scripts and
  the render log. In all, 1,011 objects and 708,628,644 bytes (`INDEX.json` sha `ab0b01d5…`); every object was re-read
  after writing and checked against its index.
- **Not in git:** no video, frame or state. Local copies are in `~/sign-translator-demos/rc0-demo-v3/`.

## Render commands (as run, 2026-12-25)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-demo-v3
RC="nice -n 10 python scripts/rc_translate.py translate"

python scripts/rc0_demo.py check-texts        # must print "no match" for all ten
$RC "I don't have any money." --config rc0 --require-switch --no-render --state-out "$DEMO/preflight/s.state.npz"

render_v3() {   # render_v3 ID "SENTENCE": RC0 (candidate v3), then candidate v2's state for the paired frames
  $RC "$2" --config rc0 --require-switch --out "$DEMO/$1/candidate-v3/avatar.mp4" --keep-frames
  $RC "$2" --config rc0-candidate-v2 --require-switch --no-render --state-out "$DEMO/$1/v2-state/s.state.npz"
}
render_v3 v1-01 "I don't have any money."
# ... and so on for v1-02 to v1-10, then:
render_v3 tree "tree"
render_v3 another "Here's another one."
```

A render took 6–14 s of Blender time; each run took 18–65 s end to end, the longer ones generating an uncached word on the
CPU first (candidate v3 keeps its own local word cache, so *ticket*, *Sunday*, *apple*, *bus* and *brother* were
generated again; every word clip has the same SHA-256 as in candidate v2's state for the same sentence).

# RC0 demo v4: RC0 as it shipped on 2026-12-26

*Kept as rendered. Since 2026-12-30 RC0 is candidate v6 (RC0 demo v6, at the end of this page), which keeps candidate
v4's words and lengths on these ten sentences; this section describes RC0 as it was on 2026-12-26, and its renders are the
"v4" side of demo v6's pairs.*

**What RC0 was from 2026-12-26 to 2026-12-29.** RC0 was candidate v4 (`configs/rc0/candidate_v4.json`), then the default of
`rc_translate.py` (`--config rc0`; from 2026-12-29 RC0 was candidate v5, candidate v4 with lever L for vocabulary misses, and since 2026-12-30 it is candidate v6, candidate v5 with the left-margin freeze;
`docs/MODEL_CARD.md` section 1 item 9): candidate v3 (RC0 demo v3 above), every other setting unchanged, with the **modality mapping** in the
word plan:
- a modal the plan would drop is signed by a vocabulary sign the recognition gates passed: *will*, *gonna* and *going to*
  as FUTURE; *have to* and *must* as MUST; *may* and *might* as MAYBE; *should* as SHOULD;
- *can't* and *couldn't* meaning inability are signed with the single sign CANNOT, never in "It can't be true", "can't
  help" or "Can't you see?";
- the clock-time mapping and fingerspelled names are **not** part of it.

It switches on only because three declared reads adopted their forms: the timed vocabulary read, the timing floor and cap
read and the meaning pack read, which found the mapping non-inferior to RC0 without it on an automatic reader (its
superiority is report only under the rule), mostly through the blank reference (model card, section 5). The configuration checks all three stored verdicts, pinned in
the code, on every run. If the third check fails, `rc0` runs candidate v3 (RC0 demo v3); if the second fails too,
candidate v2; if all fail, the official configuration with the meaning guard; each fallback is printed and named on the
output line.

**Same ten sentences, same checks.** The ten sentences are RC0 demo v1's, v2's and v3's, rendered with the same avatar
settings (768 px, EEVEE); `rc0_demo.py check-texts` printed "no match" for all ten again on 2026-12-26. A preflight run
with `--require-switch` confirmed all three switches were on before any render. Every render was made from a clean tree
(commit `aca3f3f`) and records the three stored verdicts it was switched on by. For each sentence, candidate v3's state was
also made (`--config rc0-candidate-v3 --no-render`): it has the same SHA-256 as RC0 demo v3's stored state for every one of
the ten, and where the mapping leaves the words unchanged, RC0 v4's motion equals it in every channel (only the state's
sample id, a label, differs). No sentence of the rater draw was rendered.

## The ten sentences, RC0 demo v3 against RC0 demo v4

Frames are at 24 fps. The meaning guard is version 1, RC0's default.

| id | Sentence | Words signed: v3 → v4 | Frames: official → v3 → v4 | Guard v1: v3 → v4 |
|---|---|---|---|---|
| v1-01 | I don't have any money. | NOT ANY MONEY (unchanged) | 42 → 63 → 63 | complete → complete |
| v1-02 | Please don't touch the stove. | PLEASE NOT TOUCH (unchanged) | 42 → 68 → 68 | complete → complete |
| v1-03 | She can't come to the party tonight. | SHE **NOT** COME PARTY TONIGHT → SHE **CANNOT** COME PARTY TONIGHT | 60 → 75 → **86** | **incomplete** (modal *can't* missing) → **complete** |
| v1-04 | Where can I buy a train ticket? | WHERE CAN BUY TRAIN TICKET (unchanged) | 60 → 73 → 73 | complete → complete |
| v1-05 | Is the store open on Sunday? | STORE OPEN ON SUNDAY (unchanged) | 51 → 51 → 51 | complete → complete |
| v1-06 | I need 3 apples. | THREE APPLE (unchanged) | 33 → 58 → 58 | complete → complete |
| v1-07 | The bus leaves at 7 o'clock. | BUS LEAVE SEVEN (unchanged) | 51 → 77 → 77 | incomplete (*o'clock*) → incomplete |
| v1-08 | We will have to wait for an hour. | WE WAIT FOR HOUR → WE **FUTURE MUST** WAIT FOR HOUR | 69 → 69 → **104** | **incomplete** (modal *have to* missing) → **uncertain** (mapped signs) |
| v1-09 | Why don't you sit down? | WHY NOT SIT DOWN (unchanged) | 42 → 58 → 58 | incomplete (suggestion signed with NOT) → incomplete |
| v1-10 | My brother lives in Chicago. | MY BROTHER LIVE IN (unchanged) | 42 → 58 → 58 | complete → complete |

**What changed against RC0 demo v3.**
- **Two sentences gain their modal.** "She can't come to the party tonight." was signed SHE NOT COME …, which reads "she
  does not come"; it is now SHE CANNOT COME …, and the guard marks it complete. "We will have to wait for an hour." lost
  both modals; it is now WE FUTURE MUST WAIT …, and the guard marks it **uncertain**, not complete: FUTURE and MUST are
  mapped signs that no fluent signer has confirmed for *will* and *have to*.
- **Both are longer.** Each added sign gets its own time and the floor and cap still hold: 75 → 86 frames (0.5 s longer)
  and 69 → 104 (1.5 s longer, within 1.75 times the official 69 frames, which is 121).
- **Eight sentences are unchanged**, in words, length and motion.
- **Meaning:** guard version 1 now marks 2 of the 10 incomplete (v1-07, v1-09) and 1 uncertain (v1-08), against 4
  incomplete before; version 2 marks 4 incomplete (adding v1-05's unmarked yes/no question and v1-10's dropped city name)
  and 1 uncertain, against 6 incomplete before. The meaning guard is a rule-based check of the word plan, not a reader.
- **The render checks.** All ten renders passed the renderer's acceptance and the mirror check.

On the eight sentences of `configs/rc0/demo_set.json` (text only, not rendered here) the mapping changes no word: none of
them has a modal the vocabulary can now sign, and the guard's verdicts are unchanged
(`reports/rc0_candidate_v4_reproduction.json`).

These are ten sentences, a demonstration rather than a measurement. **No Deaf reader has seen these videos**, no automatic
instrument has read these sentences, and no fluent signer has confirmed that FUTURE, MUST or CANNOT read as the English
intends.

## Where the outputs are

- **R2, write-once:** `renders/rc0-demo-v4/`. Each `<id>/candidate-v4/` holds the video (`avatar.mp4`), the record
  (`avatar.json`, with the words and frames of RC0 with and without the mapping, the rows the mapping signed, each sign's
  core and floor, and the three verdicts it was switched on by), the meaning trace, the composed state, the render folder
  (PNG frames, bundle, verification, mirror probe, re-render, Blender logs), a four-frame contact sheet (`preview.png`) and
  the run's printed output, with an `INDEX.json` of bytes and SHA-256. Each `<id>/v3-state/` holds candidate v3's state,
  record and printed output for the same sentence. `pairs/<id>.png` puts RC0 demo v3's contact sheet above v4's.
  `INDEX.json` at the prefix lists the ten items with their words, frames, cores and floors, the mapped rows, guard
  verdicts and hashes, and a paired listing of each sentence against RC0 demo v3's render. `tools/` holds the render and
  upload scripts and the render log. In all, 942 objects of 677,049,936 bytes; the top `INDEX.json` (sha `f462f78b…`)
  records 676,862,718 bytes in its `bytes` field, the sum over the files its items, pairs and tools list, without the
  `INDEX.json` files themselves. Every object was re-read after writing and checked against its index.
- **Not in git:** no video, frame or state. Local copies are in `~/sign-translator-demos/rc0-demo-v4/`.

## Render commands (as run, 2026-12-26)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-demo-v4
RC="nice -n 10 python scripts/rc_translate.py translate"

python scripts/rc0_demo.py check-texts        # must print "no match" for all ten
$RC "I don't have any money." --config rc0 --require-switch --no-render --state-out "$DEMO/preflight/s.state.npz"

render_v4() {   # render_v4 ID "SENTENCE": RC0 (candidate v4), then candidate v3's state for the paired words and frames
  $RC "$2" --config rc0 --require-switch --out "$DEMO/$1/candidate-v4/avatar.mp4" --keep-frames
  $RC "$2" --config rc0-candidate-v3 --require-switch --no-render --state-out "$DEMO/$1/v3-state/s.state.npz"
}
render_v4 v1-01 "I don't have any money."
# ... and so on for v1-02 to v1-10
```

A render took 18–30 s of Blender time; each run took 24–63 s end to end, the longer ones generating an uncached word on the
CPU first (candidate v4 keeps its own local word cache, so *ticket*, *Sunday*, *apple*, *bus* and *brother* were generated
again; every word clip has the same SHA-256 as in candidate v3's state for the same sentence). CANNOT, FUTURE and MUST were
stored words.

# RC0 demo v6: RC0 as it shipped on 2027-01-01

*Since 2027-01-02 RC0 is candidate v7: the same motion rendered with the forearm-roll fix, which removes an extra half-turn of the forearm that pinched the wrist on some frames. Demo v6's words, timing and joint positions are unchanged; only the forearm twist and wrist rotation differ. Before/after renders are in R2 under `renders/rc0-forearm-twist-2027-01-01/`.*

**What RC0 is.** Since 2026-12-30 RC0 is candidate v6 (`configs/rc0/candidate_v6.json`, `--config rc0`, the default of
`rc_translate.py`): candidate v5 with **FL0.1, the left-margin freeze**, in the composition. Candidate v5 (RC0 from
2026-12-29 to 2026-12-30, never rendered as a demo) is candidate v4 (RC0 demo v4 above) with **lever L** for vocabulary
misses: an irregular-form table and a concept map that sign a missed word with an official entry. In the 0.1 s margin
around each word's sign, FL0.1 holds the left arm and fingers at the pose nearest the sign's own first or last left-wrist
position, so the left hand no longer travels in and out of every word. Candidate v6 switches on only when five stored
verdicts, pinned in the code, adopt their forms (the timed vocabulary, timing floor and cap, meaning pack, lexical-miss
confirmation and wrist freeze stage-B reads; `reports/declared_reads.json` lists them); if any check fails, `--config rc0`
runs candidate v5, then its own fallback chain, and names the fallback on the output line.

**Same ten sentences, same checks.** The ten sentences are RC0 demo v1's to v4's, rendered with the same avatar and
settings (768 px, EEVEE; avatar code digest `5ea19db3…`, unchanged). `rc0_demo.py check-texts` printed "no match" for all
ten again on 2027-01-01, and a preflight run with `--require-switch` confirmed the switch was on before any render. Every
render was made from a clean tree at commit `c8b3caa` (main) and records the stage-B verdict it was switched on by
(`788e7403…`). For each sentence two state-only runs were made beside the render: candidate v5's state
(`--config rc0-candidate-v5 --no-render`), and a second `--config rc0` run, whose state has the same SHA-256 as the
rendered one for all ten, so the rendered output is what `rc_translate` produces on main. No sentence of the rater draw was
rendered.

## The ten sentences, RC0 demo v4 against RC0 demo v6

Frames are at 24 fps. The meaning guard is version 1, RC0's default.

| id | Sentence | Words signed (v4 = v6) | Frames (v4 = v6) | Guard v1 (v4 = v6) | Word-clip frames held by FL0.1 | Sentence frames whose `body` channel differs from candidate v5 |
|---|---|---|---|---|---|---|
| v1-01 | I don't have any money. | NOT ANY MONEY | 63 | complete | 4 | 15 |
| v1-02 | Please don't touch the stove. | PLEASE NOT TOUCH | 68 | complete | 1 | 14 |
| v1-03 | She can't come to the party tonight. | SHE CANNOT COME PARTY TONIGHT | 86 | complete | 15 | 41 |
| v1-04 | Where can I buy a train ticket? | WHERE CAN BUY TRAIN TICKET | 73 | complete | 10 | 34 |
| v1-05 | Is the store open on Sunday? | STORE OPEN ON SUNDAY | 51 | complete | 6 | 21 |
| v1-06 | I need 3 apples. | THREE APPLE | 58 | complete | 2 | 19 |
| v1-07 | The bus leaves at 7 o'clock. | BUS LEAVE SEVEN | 77 | incomplete (*o'clock*) | 4 | 17 |
| v1-08 | We will have to wait for an hour. | WE FUTURE MUST WAIT FOR HOUR | 104 | uncertain (mapped signs) | 12 | 32 |
| v1-09 | Why don't you sit down? | WHY NOT SIT DOWN | 58 | incomplete (suggestion signed with NOT) | 2 | 8 |
| v1-10 | My brother lives in Chicago. | MY BROTHER LIVE IN | 58 | complete | 8 | 26 |

"Word-clip frames held by FL0.1" is the record's `wrist_freeze.frozen_frames`, counted in the word clips before they are
joined; the sentence's frames are composed from the clips (retimed and cross-faded at the joins), so the two counts
differ.

**What changed against RC0 demo v4.**
- **Words, lengths and meaning-guard verdicts: nothing.** On all ten, candidate v6 signs the same words in the same number
  of frames as RC0 demo v4, with the same guard verdict, so lever L changes no word on these ten.
- **Motion: the left arm and left fingers only.** Against candidate v5's state for the same sentence, only two channels
  differ: `body` (which carries the arm chains) in 8 to 41 frames per sentence, and `left_hand` in every frame. The
  freeze holds the left fingers in the margins too, so the largest `left_hand` difference per sentence is 0.23 to 1.80
  (the channel's rotation values), about as large as `body`'s 0.24 to 1.90; the 5 Hz finger filter, which runs after the
  composition, then spreads smaller changes to the other frames.
  `right_hand`, the head, face, gaze, blink and contact channels are identical. In the contact sheets the clearest
  difference is at word edges: in RC0 demo v4 the left hand drops toward the bottom of the frame between signs, and in v6
  it stays nearer the sign it leaves or joins (for example v1-08's first frame).
- **The render checks.** All ten renders passed the renderer's acceptance and mirror checks and its deterministic
  re-render; record, state, PNG frames and decoded video agree on the frame count for every one; stderr holds only
  informational lines.
- **Framing, report only.** The camera is part of RC0's pinned avatar, so it was not changed. Measured on the rendered
  mesh, with the same measure on RC0 demo v4's renders beside it: no vertex passes the top edge in any frame of either.
  The most-moving 2% of mesh vertices (the hands and forearms) reach below the bottom edge, where the frame cuts at the
  hips, in 0 to 58 frames per sentence in v6 and 0 to 58 in v4, in one to six fewer frames in v6 on four sentences and
  the same number on the other six; this is a resting hand partly out of the picture. Some vertex passes the side edge
  in v1-03 (13 frames; 12 in v4), v1-04 (2; 2) and v1-07 (3; 2). In v1-03's frames this is the left hand, partly outside
  the picture at the right edge, in v4 as in v6.

**Its declared read (automatic readers only).** On 2,000 fresh DailyMoth news sentences × 15 word draws (450 FLEURS
sentences reported beside, deciding nothing), against RC0 of 2026-12-29: likelihood margin over blank **−0.0073** (95% interval −0.0103 to −0.0044;
non-inferiority margin −0.015: non-inferior, not better), sentence-specific margin +0.0006, word spotting −0.0035 (lower
bound −0.0068), BLEU −0.0007; the wrist guard passed. Raw wrist speed (shoulder widths per second) 1.486 → **1.420**
pooled, 1.532 → **1.400** left, right 1.440 unchanged: all inside the real-signer span on that set (DailyMoth news, a host
seen in training). On that set RC0 v5 was already inside the span (1.486 / 1.532 / 1.440), so the freeze lowers the wrists there but is not what puts them inside; on the OpenASL sentences where RC0 v5 read 1.623 / 1.697 / 1.549, the same change would leave the pooled reading at about 1.557, still above the span's top (1.546). (`docs/MODEL_CARD.md`, section 5).

**Against real signing on the same news sentences (report only).** Likelihood margin over blank: real 0.627, RC0 v5 0.254,
RC0 v4 0.162, official 0.152 (v5 minus v4 +0.092, 95% interval +0.081 to +0.104; v5 reaches 0.405 of real's margin). BLEU:
real 0.399, RC0 v5 0.211 on this news domain. The real reference was read from 224-px clips, which likely understates real
signing for these readers.

These are ten sentences, a demonstration rather than a measurement. **No Deaf reader has seen these videos**, no automatic
instrument has read these sentences, and nobody has judged whether the held left hand looks natural.

## Where the outputs are

- **R2, write-once:** `renders/rc0-demo-v6-2027-01-01/`. Each `<id>/candidate-v6/` holds the video (`avatar.mp4`), the
  record (`avatar.json`, with the words, frames, the wrist freeze's frozen frames and the five verdicts it was switched on
  by), the meaning trace, the composed state, the render folder (PNG frames, bundle, verification, mirror probe,
  re-render, Blender logs), a four-frame contact sheet (`preview.png`) and the run's printed output, with an `INDEX.json`
  of bytes and SHA-256. Each `<id>/v5-state/` holds candidate v5's state, record and printed output for the same sentence,
  and each `<id>/v6-repro/` the second `--config rc0` run's state. `pairs/<id>.png` puts RC0 demo v4's contact sheet
  above v6's. `INDEX.json` at the prefix (sha `2e4f7b32…`) lists the ten items with their sentence, model version
  (RC0 v6, `rc0-candidate-v6`), command, words, frames, guard verdicts, the avatar digest, the checks, the channels that
  differ from candidate v5, the framing measure, hashes, and a paired listing against RC0 demo v4's render. `tools/`
  holds the render, check and upload scripts, the render log, the checks and the check-texts outcome. In all, 1,007
  objects of 679,325,586 bytes; the top `INDEX.json` records 679,122,019 bytes in its `bytes` field, the sum over the files
  its items, pairs and tools list, without the `INDEX.json` files themselves. Every object was re-read after writing and
  checked against its index.
- **Not in git:** no video, frame or state. The local copies were deleted after the upload was verified.

## Render commands (as run, 2027-01-01)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-demo-v6
RC="nice -n 10 python scripts/rc_translate.py translate"

python scripts/rc0_demo.py check-texts        # must print "no match" for all ten
$RC "I don't have any money." --config rc0 --require-switch --no-render --state-out "$DEMO/preflight/s.state.npz"

render_v6() {   # render_v6 ID "SENTENCE": RC0 (candidate v6), candidate v5's state, and a second RC0 state-only run
  $RC "$2" --config rc0 --require-switch --out "$DEMO/$1/candidate-v6/avatar.mp4" --keep-frames
  $RC "$2" --config rc0-candidate-v5 --require-switch --no-render --state-out "$DEMO/$1/v5-state/s.state.npz"
  $RC "$2" --config rc0 --require-switch --no-render --state-out "$DEMO/$1/v6-repro/s.state.npz"
}
render_v6 v1-01 "I don't have any money."
# ... and so on for v1-02 to v1-10
```

One Blender render ran at a time. A run took 25–66 s end to end; the longer ones generated an uncached word on the CPU
first (*ticket*, *Sunday*, *apple*, *bus*, *brother*).
