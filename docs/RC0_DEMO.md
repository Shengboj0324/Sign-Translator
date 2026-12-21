# RC0 demo set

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
