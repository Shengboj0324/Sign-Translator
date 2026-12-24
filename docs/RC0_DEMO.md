# RC0 demo set

*Two parts: the eight official-form demos rendered on 2026-12-21, then the RC0 demo v1, ten sentences rendered on
2026-12-23 as RC0 ships: the official configuration with the meaning guard.*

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
