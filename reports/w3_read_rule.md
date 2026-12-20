# W3 read rule

**Declared 2026-12-20 15:49 UTC** by the coordinator under the owner's delegation (owner rules of 2026-12-20: full autonomy, accuracy first), after two independent reviews of the code and this rule (go; all findings fixed). Code: merge of branch w3-read (ba66455, 3dee7bb, 3bbf1d7).

The job refuses a full read unless `W3_DECLARED` is this file's SHA-256 (`scripts/w3_read.py preflight`). Nothing below has been read on D20.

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
  | `still_two_view`, `still_monocular` | Each path's still pose: its nearest-filled middle frame held. For the still-pose margin, report only |
  | **`nearest_signavatars`** | The primary form: SignAvatars fingers, smoothed stream, nearest-filled |
  | `real_signavatars` | The same fingers with their own marks |
  | `real_signavatars_unsmoothed` | Calm-finger control |
  | `real_signavatars_monocular_thumb` | Thumb control |
  | `still_signavatars` | SignAvatars' still pose, report only |
  | `real_signavatars_wrist` | Optional, report only |

- **Inputs.** The 500 SignAvatars members and the SMPL-X model are pinned by SHA-256. They are converted on the pod's disk and never written to R2. A copy of the conversion index, hashes and counts only, is uploaded with the reports.
- **Layout.** The SignAvatars layout is accepted only on the two hand channels. Monocular and two-view inputs are byte-identical to before.

## Controls before any SignAvatars form

Each instrument's anchors must reproduce their stored reads first. A miss voids that instrument's read (status 3), and no SignAvatars form is read on it.

Every comparison is exact: hypotheses and per-clip NLL, clip by clip, against hash-pinned stored forms, within `parent_lib.same_read`'s limits.

| Instrument | Control |
|---|---|
| v1 | Real two-view and blank against the pinned canary (4.493, 1.680). Real two-view, blank, nearest two-view and nearest monocular against the parts job's stored forms. Real monocular against the path read's (`c0af37f3`), still two-view against the sensitivity ladder's (`a5ed3195`). Nearest two-view also against `tok_v1`'s stored nearest fill (`e1bfd0ac`). |
| Parent | Real two-view, blank, nearest two-view and still two-view against the parts job's stored parent forms. |
| Mirror | Its seven anchors, stills included, against its stored report's values and stored forms, by full hash. |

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
| **Unresolved** | The gap between two-view and monocular isn't resolved: its interval holds 0. Checked first. The gap may have either sign: on the mirror, monocular reads above two-view (BLEU −1.080 [−1.886, −0.323], likelihood −0.262 [−0.292, −0.232]), and the share is then still SignAvatars' place from monocular (0) toward two-view (1). |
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

**Order and voids.**
- v1 reads first.
- **A void v1 read decides nothing,** and the job stops there.
- **A void parent or mirror read stops nothing:** v1's category still decides. The void instrument is reported void, and the job ends with status 3 so the operator sees it.
- A failed parent or mirror read is reported the same way, with status 1.
- A rerun of a void read needs new code and a recorded cause.

## The controls, read as stated here

- **Calm fingers.** SignAvatars' fingers move about 53°/s against monocular's 190 and two-view's 111. The unsmoothed stream moves 73°/s. The unsmoothed form's position is reported on the marked pair beside `real_signavatars`, with their paired difference.
  - If its category differs from `real_signavatars`' on either metric, the instrument is **smoothness-sensitive**.
  - A two-view-like v1 that is smoothness-sensitive counts toward W7 only if W4 is clear, and the report says that part of the result may be smoothness rather than better hands.
- **Thumb.** SignAvatars' thumb barely moves: about 1.5° against 13–22° for the fingers. The monocular-thumb form's position and its difference from `real_signavatars` are reported.
  - It moving toward two-view says the thumb's absence costs SignAvatars on that instrument.
  - It changes no category.
- **Wrist (optional).** Report only.
- **Still-pose margin.** Each form's likelihood over its own path's still pose is reported beside the blank margin: two-view and monocular forms over their stills, SignAvatars forms over `still_signavatars`. So is the SignAvatars form's position on that margin. Report only: it decides no category.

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
  - 36 form reads (12 forms on each of 3 instruments) at about 1–1.5 minutes each, about 40–55 minutes;
  - merges and the verdict, about 5 minutes.
- **Total:** about 1.2 hours, **about $1, range $0.80–2.60**. The measured cost is to be reported beside this estimate.
- **Worst case:** the job checks its 3-hour budget before every step, and a step started just under it can run its 1-hour timeout. So the worst case is **4 hours, about $3.50**, under $5/h throughout.
