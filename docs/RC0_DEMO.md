# RC0 demo set

*Two parts: the eight official-form demos rendered on 2026-12-21, then the RC0 v1 plan (not rendered).*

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

# RC0 v1 demo plan: official against candidate (not rendered)

*Plan only, written 2026-12-23. Nothing below has been rendered. The candidate side runs only after the stacked read's
stored verdict switches `rc0-candidate` on. Until then `--config rc0-candidate` falls back to the official form, so a
pair would show the same video twice.*

## Which sentences may be shown

- **Only sentences written for this demo** (2026-12-23), plus *Where can I buy a train ticket?* from the set above
  (`new-2`). None comes from a corpus.
- **Not used:** the rater draw's 260 sentences, D20, C20, the reserve, and the stacked read's FLORES sentences. The six
  D20 sentences above are not reused for RC0 v1.
- **Checked by `rc0_demo.py check-texts`**, by normalised text (`round20_lib.text_key`). It fails closed if any demo
  sentence matches a caption in How2Sign's train, val or test CSVs, original and re-aligned, for every signer. That
  covers D20, C20, the reserve and the rater draw without opening their lists. It also fails on any 2M-Flores-ASL /
  FLORES-200 sentence, dev (the stacked read's source) and devtest. It prints only match or no match per id.
- **Outcome, run 2026-12-23 on R2: no match for all ten** (v1-01 to v1-10; exit 0). Run it again if a sentence changes.
- **Chosen to show what RC0 does and fails to do.** That means negation, questions, numbers, and failure and incomplete
  cases, including one the meaning guard does not catch. The sentences were not chosen by how a render looks; none has
  been rendered.

## The ten pairs

The planned words and the meaning guard's verdict below come from the official r10 vocabulary and the stored gate's
fixes and admitted words, using this commit's code. They are text only: no model, no render, and no instrument. The
candidate's verdict counts the NMM layer's scopes, so a headshake over the plan's signs can realise a negation. A
render's own record is the authority; if it differs from this table, the record wins and the table is corrected.

| id | Sentence | Shows | Official: words / guard | Candidate: words / guard |
|---|---|---|---|---|
| v1-01 | I don't have any money. | negation (*n't*) | ANY MONEY / **INCOMPLETE**: negation *don't* missing | NOT ANY MONEY / COMPLETE |
| v1-02 | Please don't touch the stove. | negation in a request | PLEASE TOUCH / **INCOMPLETE**: negation *don't* missing | PLEASE NOT TOUCH / COMPLETE (*stove* dropped: not in the vocabulary) |
| v1-03 | She can't come to the party tonight. | negated modal | SHE COME PARTY TONIGHT / **INCOMPLETE**: negation and modality *can't* missing | SHE NOT COME PARTY TONIGHT / **INCOMPLETE**: modality *can't* missing, negation uncertain (*to verify with the gate*: NOT depends on the gate's targets) |
| v1-04 | Where can I buy a train ticket? | wh-question | WHERE CAN BUY TRAIN TICKET / COMPLETE | the same words, with the wh brows / COMPLETE |
| v1-05 | Is the store open on Sunday? | yes/no question | STORE OPEN ON SUNDAY / COMPLETE | the same words, with the yes/no raise / COMPLETE |
| v1-06 | I need 3 apples. | number (digit) | APPLE / **INCOMPLETE**: number *3* missing | THREE APPLE / COMPLETE (*need* dropped) |
| v1-07 | The bus leaves at 7 o'clock. | number with a unit: failure | BUS LEAVE / **INCOMPLETE**: number *7* and unit *o'clock* missing | BUS LEAVE SEVEN / **INCOMPLETE**: unit *o'clock* missing |
| v1-08 | We will have to wait for an hour. | modality: failure | WE WAIT FOR HOUR / **INCOMPLETE**: modality *have to* missing | the same / **INCOMPLETE** |
| v1-09 | Why don't you sit down? | suggestion: the candidate's regression (known issue, kept as measured) | WHY SIT DOWN / COMPLETE | WHY NOT SIT DOWN / **INCOMPLETE**: negation added from *don't* (a suggestion); a headshake may be drawn |
| v1-10 | My brother lives in Chicago. | dropped name: a failure the guard does not flag | MY BROTHER LIVE IN / COMPLETE (*Chicago* dropped) | the same / COMPLETE (*Chicago* dropped; names are not critical, and nothing is fingerspelled) |

**What the pairs can and cannot show.**
- Each pair differs only by the candidate's components:
  - the finger filter (calmer fingers);
  - the vocabulary fixes (NOT, digits, gated words);
  - the NMM layer (headshake, question brows).
- Words appear in English order on both sides, and pronouns are mostly dropped.
- A pair shows what the plan carries. It cannot show whether a signer understands either video; no Deaf reader has seen
  them.
- v1-03, v1-07, v1-08, v1-09 and v1-10 are failures. They are shown on purpose and must not be dropped from any
  published set.

**Words not stored.** *ticket*, *Sunday*, *apple*, *bus* and *brother* are in no stored word cache. Each is generated on
the Mac's CPU on first use, which takes about 30–40 s and is kept under `--work-dir`. *ticket* reproduces the archived
`new-2` word. A CPU word is not bit-identical to a GPU one (section 6 of the model card).

## Render commands (to run after the verdict; not run)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
DEMO=~/sign-translator-demos/rc0-v1           # local; keep at least 40 GB free (rc0_demo.MIN_FREE_GB)
RC="nice -n 10 python scripts/rc_translate.py"

set -e
# 0. The texts, then a preflight: the candidate must be switched on (state only, no render; exits non-zero otherwise)
python scripts/rc0_demo.py check-texts
$RC "I don't have any money." --config rc0-candidate --require-switch --no-render --state-out "$DEMO/preflight/s.state.npz"

# 1. One pair per sentence: official (meaning guard on: the record changes, the video does not) and candidate, which
#    stops with a non-zero exit instead of falling back if the verdict does not switch it on
pair() {   # pair ID "SENTENCE"
  $RC "$2" --config rc0-official --meaning-guard   --out "$DEMO/$1/official/avatar.mp4" --keep-frames
  $RC "$2" --config rc0-candidate --require-switch --out "$DEMO/$1/candidate/avatar.mp4" --keep-frames
}
pair v1-01 "I don't have any money."
pair v1-02 "Please don't touch the stove."
pair v1-03 "She can't come to the party tonight."
pair v1-04 "Where can I buy a train ticket?"
pair v1-05 "Is the store open on Sunday?"
pair v1-06 "I need 3 apples."
pair v1-07 "The bus leaves at 7 o'clock."
pair v1-08 "We will have to wait for an hour."
pair v1-09 "Why don't you sit down?"
pair v1-10 "My brother lives in Chicago."
```

Each command prints the record's path and then `<video>\tmeaning: <verdict>`. Each writes `avatar.json` (the record),
`avatar.state.npz`, `avatar.meaning_trace.json` and `avatar.render/`. When the NMM layer draws a marker, the candidate
also writes `avatar.state.face_baseline.json`. After the renders:
- check that every candidate record has `config.switch.on` true;
- check that every pair's words and guard verdicts match the table above, or correct the table;
- store each `<id>/` write-once under a new R2 prefix (`round20/rc0-v1-demo/`), with an `INDEX.json` as for the set
  above.
