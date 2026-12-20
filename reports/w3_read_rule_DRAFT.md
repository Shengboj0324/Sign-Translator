# W3 read rule — DRAFT (not declared; no clock time)

This is a draft for the owner and the reviewers. It becomes the declared rule only when it is copied to `reports/w3_read_rule.md` without the word "draft", a UTC clock time is added (read from the clock, not guessed), and it is committed before the read. The job refuses a full read unless `W3_DECLARED` is that file's SHA-256. Nothing below has been read on D20.

## Question

Does real D20 signing with **SignAvatars' hands** read like the **two-view** path or like the **monocular** path, on each of three instruments: v1, v1's parent, and the mirror?

The body, wrist, face and everything else stay the monocular path's. So the read changes only where the fingers come from. Two earlier results frame it:
- **The path read:** on v1, monocular reads far below two-view (marks-free 2.653 against 4.621 BLEU).
- **The mirror:** an instrument trained on monocular reverses that.

## What is read

- **The clips.** D20's 500 sentences, each at its own true length and resampled to 24 fps, as the stored path reads were.
- **The lists that are not read.** C20, the reserve (at most 562 sentences) and How2Sign test are not read. The list is `s2_lib`'s pinned D20, and the lookup refuses c00 and any other partition.
- **The instruments**, each pinned by checkpoint hash:

  | Instrument | Checkpoint | Step |
  |---|---|---|
  | v1 | `L.TRANSLATOR_RUN` | 9,000 |
  | Parent | `path_parts.UNFITTED_*` | — |
  | Mirror | `back-translator-kp2d-uwb-ft-mono-v1` | 9,000 |

- **Forms**, the same on each instrument:

  | Form | What it is |
  |---|---|
  | `real_two_view`, `real_monocular` | Anchors, marked |
  | `nearest_two_view`, `nearest_monocular` | Anchors, marks-free (nearest fill) |
  | `blank` | At the two-view clip's length |
  | **`nearest_signavatars`** | The primary form: SignAvatars fingers, smoothed stream, nearest-filled |
  | `real_signavatars` | The same fingers with their own marks |
  | `real_signavatars_unsmoothed` | Calm-finger control |
  | `real_signavatars_monocular_thumb` | Thumb control |
  | `real_signavatars_wrist` | Optional, report only |

- **Inputs.** The 500 SignAvatars members and the SMPL-X model are pinned by SHA-256. They are converted on the pod's disk and never written to R2.

## Controls before any SignAvatars form

Each instrument's anchors must reproduce their stored reads first. A miss voids that instrument's read (status 3), and no SignAvatars form is read on it.

| Instrument | Control |
|---|---|
| v1 | Real two-view and blank against the pinned canary (4.493, 1.680; hypotheses and per-clip NLL). Real monocular 2.849, nearest two-view 4.621 and nearest monocular 2.653 BLEU, each within 0.05. |
| Parent | Real two-view 2.130, nearest two-view 2.207 and blank 1.058 BLEU, each within 0.05. |
| Mirror | Its five anchors against its stored report's values and stored forms, by full hash. |

## Primary measure, per instrument

Two metrics on the shared clips:
- **BLEU.**
- **Likelihood margin over blank:** each clip's NLL of its own reference under blank, minus under the form, in nats, averaged over clips.

On each metric, the SignAvatars form's **position** between the monocular form (0) and the two-view form (1) of the same kind:

  share = (SA − monocular) / (two-view − monocular)

It comes with a **paired 95% bootstrap interval**: clips resampled jointly for all forms, n 2,000, seed 0.

**The primary pair is marks-free:** `nearest_signavatars` between `nearest_monocular` and `nearest_two_view`. This follows the path read, whose label rested on the marks-free pair because marks moved the two metrics in opposite directions. The marked pair (`real_signavatars` between `real_monocular` and `real_two_view`) is reported beside it and decides nothing.

## Decision categories, fixed in advance

Per instrument and per metric, on the primary pair's 95% interval [lo, hi]:

| Category | Condition |
|---|---|
| **Unresolved** | The gap between two-view and monocular isn't resolved: its interval doesn't lie above 0. Checked first. |
| **Two-view-like** | lo ≥ 2/3 |
| **Monocular-like** | hi ≤ 1/3 |
| **Between** | 0 < lo and hi < 1, and neither condition above |
| **Unresolved** | Anything else: an interval too wide to place |

**The instrument's category is the metrics' common category. If BLEU and likelihood fall in different categories, it is unresolved.**

An interval wholly above 1 is still two-view-like, and one wholly below 0 still monocular-like. Each is flagged as "investigate before believing it".

## What each category leads to

**v1's category decides.** The plan's W3, W6 and W7 rules name v1.

| v1's category | What follows |
|---|---|
| **Two-view-like** | Better hands recover v1's two-view reading, so the hands are a large part of v1's path gap. W7 (re-extraction) becomes a candidate, but **only if W4 also finds monocular handshapes wrong**. Without W4's agreement, no W7. |
| **Monocular-like** | Better hands don't recover v1's reading, so its path gap lies elsewhere: body, wrist, timing, or v1's fit to two-view. No W7 for v1's sake, and the work goes to generation. |
| **Between** | Better hands recover part of it. No W7 on this alone: W4 decides. |
| **Unresolved** | **W6** (one instrument trained on both paths), then decide. |

**The parent and the mirror stand beside v1 and decide nothing alone.**
- **The parent placing SignAvatars differently from v1:** v1's fit to two-view keypoints is part of what v1 reads.
- **The mirror placing SignAvatars with monocular:** expected of an instrument trained on that path, and not evidence on content.

**A void read of any instrument decides nothing.** A rerun needs new code and a recorded cause.

## The controls, read as stated here

- **Calm fingers.** SignAvatars' fingers move about 53°/s against monocular's 190 and two-view's 111. The unsmoothed stream moves 73°/s. The unsmoothed form's position is reported on the marked pair beside `real_signavatars`, with their paired difference.
  - If its category differs from `real_signavatars`' on either metric, the instrument is **smoothness-sensitive**.
  - A two-view-like v1 that is smoothness-sensitive counts toward W7 only if W4 is clear, and the report says that part of the result may be smoothness rather than better hands.
- **Thumb.** SignAvatars' thumb barely moves: about 1.5° against 13–22° for the fingers. The monocular-thumb form's position and its difference from `real_signavatars` are reported.
  - It moving toward two-view says the thumb's absence costs SignAvatars on that instrument.
  - It changes no category.
- **Wrist (optional).** Report only.

## Multiplicity

- **What is judged.** Three instruments, two metrics, two pairs. Each instrument is judged on its own and nothing is pooled. Only v1's category leads anywhere, and the parent and the mirror are context.
- **Agreement is required.** Requiring both metrics to agree is a conjunction, which is conservative against false placements.
- **Intervals.** The category uses 95% intervals. The report also gives each primary interval at 98.3% (Bonferroni over the three instruments) and says whether any category would change. That changes no category.
- **Controls and secondary rows.** The controls, the marked pair, the per-signer rows (c01, c03, c05) and the hand statistics are report only.

## What this cannot show

- **No human comprehension.** No instrument reading shows that a person understands the signing.
- **No path is ground truth.**
  - Two-view rests on Sapiens keypoints.
  - SignAvatars rests on its own detector and an SMPL-X prior.
  - Monocular rests on MediaPipe.
- **Training overlap.** v1 trained on 234 of D20's clips and selected on 265 more. The mirror trained on the same 234, and the parent never saw How2Sign.
- **M1.** Nothing here moves M1 or touches C20.

## Cost and time (estimated, not measured)

- **Pod:** one NVIDIA L40S, at about $0.86/h and within $5/h all in.
- **Steps:**
  - setup, pins and the smoke, about 15 minutes;
  - conversion, about 5 minutes;
  - 27 form reads (9 forms on each of 3 instruments) at about 1–1.5 minutes each, about 30–40 minutes;
  - merges and the verdict, about 5 minutes.
- **Total:** about 1 hour, **about $1, range $0.80–2.60** within the job's 3-hour budget (`BUDGET_SECONDS`). The measured cost is to be reported beside this estimate.
