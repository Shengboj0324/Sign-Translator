# RC0 demo set

There are eight sentences, rendered with the official configuration (`configs/rc0/official.json`) at commit 4ec2730.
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

**Timing.** Each sentence took 20–26 s end to end on the Mac, one at a time under `nice`. The one uncached word,
*ticket*, took 39 s to generate on CPU on the first run, and was cached for the second.
