# Safety and ethics notes

*For the owner and your adult sponsor. Draft, 2026-12-28. This is practical guidance, not legal, tax or ethics approval. The review board, and your parent or guardian, decide.*

You are under 18 and you will be meeting adults you don't know, handling money and keeping private data. Each of these is manageable, with an adult involved from the start.

## 1. Your safety as a minor

**Before any outreach**
- [ ] **Choose an adult sponsor:** a parent or guardian, plus ideally a teacher (for example a science or research teacher at your school) who knows the project. Name them on the flyer and copy them on every email to an organisation.
- [ ] **Your parent or guardian agrees** to the plan in writing, including meeting adults, payments and where data is kept.
- [ ] **Set up a project-only email** and, if possible, a phone number that isn't your personal one (for example a number your parent manages). Deaf people can reach a voice number through VRS, with an interpreter relaying the call; you don't need a videophone number, and as a hearing person you shouldn't register for one.
- [ ] **Never give out** your home address, your school schedule or your personal social media.

**Meeting people**
- **Only in public places, in the daytime,** such as a public library (the SF Public Library's Deaf Services Center, or a study room at your local library), or an organisation's office when it invites you.
- **An adult goes with you,** or is nearby in the same building, for every in-person meeting. Tell them when and where before you go, and check in afterwards.
- **Never** go to a reviewer's home, invite one to yours, or get into anyone's car.
- **Video calls** for sessions are fine, with your parent aware of the times. Use the project account. Don't record unless the person ticked the filming consent.
- **Organisations first** (`APPROACH_GUIDE.md` §2): don't approach individuals at events.
- **Leave** any situation that feels wrong, and tell your adult sponsor. If anyone asks for personal meetings, gifts or contact outside the study, stop and tell your sponsor.

## 2. The review board

`OPERATOR_GUIDE.md` §10 already says everything goes to the review board before any session. For recruitment, that means:

- [ ] **Decide who the board is.** Options to ask about: your school's science research committee, if it reviews projects with human participants; a university researcher willing to sponsor the study under their institution's IRB; or an independent IRB (these charge fees). Ask your teacher first. Write down the board's name; it goes on the flyer.
- [ ] **Give the board this kit**, with `CONSENT_FORM.md`, `CHECKER_CONSENT_FORM.md`, `DEBRIEF.md`, `AMENDMENT_RATER_SUPPORT_DRAFT.md` and the questions in `OPERATOR_GUIDE.md` §10. Add these recruitment questions:
  1. Is a minor allowed to recruit and consent adult participants, and what adult role is required?
  2. Is the flyer's wording, including "computer-made figure" and the time and pay statements, accurate enough?
  3. Is the sign-up form acceptable, and how long may responses be kept?
  4. Which channels are acceptable (public posting sites, newsletters, meetings)?
  5. Who is the independent contact on the forms, other than you?
- [ ] **Relationship-building may start before the decision** (asking organisations for advice). **Sign-ups, screening and consent wait for it.** If you post the flyer early, say "Sign-ups open [date]".

## 3. Payment

- **Rate:** $35 per hour, everywhere (owner's decision, 2026-12-29): flyer, consent forms, `FOR_REVIEWERS.md`, `CHECKER_GUIDE.md`, `OPERATOR_GUIDE.md` §10 and the protocol. Tell the board the rate with the rest of the study.
- **Budget at $35 per hour,** before consent, instructions, practice and breaks: pilot 20 rater hours (8 × 2.5 h) ≈ **$700**; main read 75 rater hours (9 × about 8.3 h) ≈ **$2,625**, the same figures as `OPERATOR_GUIDE.md` §10; checker [number of recordings] × 2 min; plus interpreters, a Deaf adviser and the ASL flyer video. Count everything as paid time: the protocol pays for all work, including the pilot, and pays for time spent even when someone stops.
- **How:** through your parent or guardian, because a minor usually can't hold the accounts or sign the agreements involved. Common methods: check, an electronic payment from your parent's account, or gift cards. Let the reviewer choose among the options you offer. Gift cards are convenient but less flexible; ask the board whether they are acceptable.
- **When:** say when payment is made, for example within 7 days of each part, and keep to it.
- **Receipts:** give a receipt for every payment, showing the reviewer's code, date, hours, rate, amount and method, signed by you and your parent. Keep the copy with the name key, privately. Record `receipt_id` and the amounts in the tracker.
- **Never collect** bank or card numbers, Social Security numbers or ID copies yourself. If tax paperwork turns out to be needed, your parent or the sponsoring institution handles it. Ask them before payments start; don't guess.
- **Don't** make payment depend on finishing, on giving answers a certain way, or on recruiting others.

## 4. Privacy of reviewer data

- **Three separate places, all outside the repo:**
  1. the **name key** (your private copy of `name_key_template.csv`): names and contact details, linked to codes;
  2. the **tracker** (your private copy of `tracker_template.csv`): codes only, never names;
  3. **consent forms and receipts**: paper in a locked place, or scanned to private storage.
- **Never in the repo:** sign-ups, names, contact details, screening notes, consent forms, receipts, ASL video replies or session recordings. `reviewer_package/.gitignore` and this folder's `.gitignore` block common file names, but keep filled files out of the repo folder altogether. Before any commit, check `git status` shows no filled file.
- **Storage:** private, access limited to you and your adult sponsor. The consent forms don't yet say where answers are stored or for how long; that is a board question (`OPERATOR_GUIDE.md` §10).
- **ASL video replies** contain a person's face. Keep them only as long as you need to answer, then delete them, unless the person agreed otherwise.
- **Hearing status and language background** are sensitive. Ask only what the screening needs, and record it only in the private tracker.
- **Never** discuss who is taking part, even with organisations that helped. Report back only in totals.
- **Deletion:** delete sign-up data of people not enrolled by the date on the form. Honour deletion requests until the date on the consent form, and record the date in the tracker.

## 5. Honesty and respect

- Don't overstate the project. It is research, not a communication tool, and it must never replace an interpreter.
- Tell people the full time and pay before they agree.
- The pilot's partial disclosure is the board's decision. Recruitment materials say no more than `FOR_REVIEWERS.md` does, and no less.
- Report the study's results back to the community that helped, in plain English and, if you can, in ASL.
