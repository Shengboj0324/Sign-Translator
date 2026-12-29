# Recruitment kit

*For the owner. Drafted 2026-12-28. Nothing in this folder has been sent, posted or shared. Every placeholder in [square brackets] needs filling before use.*

The study needs **18 people**: 8 pilot raters (R01 is the first), 9 main raters, and 1 Deaf negation checker (`OPERATOR_GUIDE.md` §10). This kit is for finding them in the Bay Area Deaf community, in a way that is respectful, safe for you as a minor, and fits the protocol.

| File | What it is |
|---|---|
| `FLYER.md` / `FLYER.pdf` | One-page flyer in plain English, with tear-off contact tabs. Rebuild the PDF with `build_flyer_pdf.sh` after filling the placeholders |
| `APPROACH_GUIDE.md` | How to approach organisations first, Deaf culture etiquette, a short in-person script, answers to likely questions, and an email draft for coordinators |
| `CONTACTS_BAY_AREA.md` | Researched list of Bay Area organisations, colleges and groups, with official websites, general contact routes only, how to ask, and cautions. Checked 2026-12-28 |
| `SCREENING_CHECKLIST.md` | Eligibility and conflict checks for each role, matching the protocol |
| `SIGNUP_FORM_TEMPLATE.md` | Question list for a Google Form, with settings |
| `tracker_template.csv` / `name_key_template.csv` | Blank tracker (code, role, status, consent, payment) and a separate name-to-code key. Fill copies **outside the repo** |
| `SAFETY_AND_ETHICS.md` | Safety for a minor researcher, the review board, payment and receipts, privacy of reviewer data |

## Order of work

1. **Before any outreach:** read `SAFETY_AND_ETHICS.md`. Choose your adult sponsor (a parent or teacher) and set up a project-only email. Take the flyer and this kit to the review board with the consent forms.
2. **Ask a Deaf community member to review the flyer**, and pay them for their time. If possible, also pay a Deaf signer to record an ASL version of the flyer (a real person, never the program's output).
3. **Organisations first** (`APPROACH_GUIDE.md` §2, `CONTACTS_BAY_AREA.md`). Ask permission before posting anything or attending any event to recruit.
4. **Sign-ups** come through the form, email, text or ASL video. Screen each person (`SCREENING_CHECKLIST.md`) and give them a code in the tracker.
5. **Consent** only after the board's decision, explained in ASL, using `CONSENT_FORM.md` or `CHECKER_CONSENT_FORM.md`.

## Rules that apply to every piece of outreach

- **No generated video or still, ever.** Do not show, post or link any clip the program made, in any form. The negation checker must never have seen a generated clip (`AMENDMENT_RATER_SUPPORT_DRAFT.md` §2): one generated still on a flyer could disqualify the best checker candidate. It also protects the pilot's blinding.
- **Do not link the GitHub repository** or any page that shows demo clips. The README carries generated demo clips.
- **Do not describe the pilot's design** (scrambled order, stitched clips, word order). Use only the words in `FOR_REVIEWERS.md`: some videos may be hard or poor, some on purpose.
- **Plain words.** The flyer says "computer program" and "computer-made figure", like `FOR_REVIEWERS.md`. It uses no technical terms. If someone asks how the program works, answer honestly.
- **No personal data in the repo.** Sign-ups, names, contact details, filled trackers and screening notes stay in private storage (`OPERATOR_GUIDE.md` §6). The repo's `.gitignore` already blocks `*_PRIVATE.csv`, and this folder's adds more patterns, but don't rely on it: keep filled files outside the repo.

## Points to settle before printing

- **Time (owner's decision, 2026-12-29).** The flyer, the script and the coordinator email lead with short sessions, about 30 to 60 minutes each, at home, any time, and say only that each person is told their exact total before they agree. The totals themselves are given at screening and before consent (`SCREENING_CHECKLIST.md` §5, `SIGNUP_FORM_TEMPLATE.md`): pilot about 2.5 hours (`FOR_REVIEWERS.md`), main read about 8.3 hours (`OPERATOR_GUIDE.md` §10), checker by the number of recordings. Informed consent needs that figure.
- **Pay (owner's decision, 2026-12-29).** $35 per hour everywhere: this kit, the consent forms, `FOR_REVIEWERS.md`, `CHECKER_GUIDE.md`, `OPERATOR_GUIDE.md` §10's budget and the protocol §4. Payment method and timing are still to fill in.
- **Hearing certified raters** (RID/NIC or ASL teaching credentials) are allowed by the protocol, but the amendment that reports them apart is still a draft. The flyer recruits Deaf signers only. Contact interpreters' groups for raters only after the board decides.

## Tracker columns

Copy `tracker_template.csv` and `name_key_template.csv` to private storage as `tracker_PRIVATE.csv` and `name_key_PRIVATE.csv`, and delete the example row. The tracker holds codes only; names and contacts live only in the name key.

| Column | Values |
|---|---|
| `code` | R01, R02 … for raters; a separate code (for example C01) for the checker |
| `role` | `pilot`, `main`, `checker`, `reserve`, `none` |
| `group` | From the packet's roster, once assigned |
| `source` | Where they heard of the study, to thank organisations |
| `status` | `interested` → `screened` → `eligible` → `consent_scheduled` → `consented` → `active` → `complete`; or `waitlist`, `not_eligible`, `withdrew` |
| `deaf_or_certified` | `Deaf`, or `hearing_certified` (only if the board accepts amendment §1) |
| `seen_generated_clips` | `yes`, `no`, `unsure`. A checker needs `no` |
| `conflict_flags` | `none`, or a short code; details stay in the screening sheet |
| `consent_*` | Form version and date; the four optional consents as `yes`/`no` |
| `excluded_from_main` | `yes` for every pilot rater and the checker |
| `stage*` | Dates stage 1 returned, stage 2 released and returned |
| payment columns | Hours, rate, amount due and paid, date, method, receipt number |
| `debrief_given_date` | Pilot raters, after all sheets return |
| `deletion_requested_date` | If they ask, and before the consent form's date |

The 64-hex reviewer keys are generated later by the packet tools and are not part of this tracker.

## Rebuilding the PDF

```
reviewer_package/recruitment/build_flyer_pdf.sh
```

It needs `pandoc` and Google Chrome (both on the Mac). It turns `FLYER.md` into HTML with `flyer.css`, adds the tear-off tabs from `flyer_tabs.html`, and prints `FLYER.pdf` on one US Letter page. The script fails if the flyer runs over one page, so check it after you fill the placeholders. The body text is 12 pt to fit the tear-off tabs; for larger type, print it scaled up on 11 × 17 in paper. In `flyer_tabs.html`, put the part of the email before the @ on the first line and the rest on the second.
