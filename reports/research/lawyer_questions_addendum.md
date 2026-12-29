# Lawyer questions: addendum to O2 (A8)

Written 2026-12-29 (UTC). This adds to the open lawyer questions in `reports/research/clean_retrain_plan.md` §7 (O2). The planned licence for the weights is **CC BY-NC-SA 4.0**: non-commercial, released publicly on GitHub with code and documentation. This is research, not legal advice.

## Q1. CC BY-SA evaluation data alongside CC BY-NC-SA weights

**Facts.**
- We hold 2M-Flores-ASL (Meta; CC BY-SA 4.0, [HF card](https://huggingface.co/datasets/facebook/2M-Flores-ASL)) and FLEURS-ASL (Google; CC BY-SA 4.0).
- Today they are used only as **held-out evaluation** data:
  - pose states are extracted from the videos;
  - generated output is compared against them;
  - never a training input.
- Some instruments (the back-translator and recogniser used to grade the model) may have seen FLORES devtest clips. These instruments are not shipped.

**Questions.**
1. Does using BY-SA material **only to evaluate** a model make the released weights, or the published evaluation results, "Adapted Material" under CC BY-SA 4.0 §1(a)? We assume not, because the weights contain nothing derived from the data. Please confirm.
2. If we later **train** on 2M-Flores or FLEURS: BY-SA 4.0 §3(b) requires adaptations to carry BY-SA or a "BY-SA Compatible License". CC's compatibility list does not include BY-NC-SA.
   - Are weights trained partly on BY-SA data "Adapted Material"?
   - If they are, can they be released under BY-NC-SA, or would that need BY-SA (and so allow commercial use)?
3. Do published per-sentence evaluation outputs need BY-SA attribution or share-alike? Examples: avatar renders of sentences from the FLORES text, or scores keyed to FLEURS clip ids.
4. Does the FLORES **text** licence (CC BY-SA 4.0) affect publishing the English sentences we translate in demos?

## Q2. Dataset addenda that bind generated outputs (STS-Mocap-v1 type)

**Facts.**
- STS-Mocap-v1 (KTH; [HF](https://huggingface.co/datasets/AnnaKlez/STS-Mocap-v1)) is CC BY-NC-SA 4.0 plus a `LICENSE_DATA_ADDENDUM.md`. The addendum says that by accessing the data the user agrees to it, and that it prevails over CC BY-NC-SA. In it:
  - §2.1 requires model outputs and synthetic motion to carry "terms no less restrictive than CC BY-NC-SA 4.0 and this Addendum";
  - §1.2 bars training or evaluating any system "designed for biometric identification";
  - it is governed by Swedish law and mentions GDPR Art. 9.
- We have **not** downloaded it, and we recommend not using it.

**Questions.**
1. Can a licensor attach extra restrictions to CC BY-NC-SA 4.0? CC 4.0 §2(a)(5)(B) forbids downstream restrictions *by recipients*, but the original licensor may add terms. If it does, is the combination still a CC licence for compatibility purposes?
2. If such data were used, would every generated animation the project publishes (demo videos, rater stimuli) have to carry the addendum?
3. Would an internal privacy test (gate M), which trains a classifier to check that generated motion *cannot* identify training signers, breach a §1.2-type clause ("evaluate … any system designed for biometric identification")? This matters for any future source with similar terms.
4. Does downloading from a page that says "by accessing … you agree" create a binding contract for a US individual? If so, what review should the owner do before any such download?

## Q3. Public-domain status of interpreted US government video

**Facts.**
- Wikimedia Commons lists about 122 h of White House briefings and remarks (2021–2024) with an ASL interpreter inset, tagged `{{PD-USGov-POTUS}}`.
- Other agencies (CDC, FEMA, IRS) publish ASL videos, mostly on YouTube, where the YouTube Terms of Service forbid downloading anyway.
- Interpreters are a mix of federal staff and **contractors**. 17 U.S.C. §105 removes copyright only from works "prepared by an officer or employee of the United States Government as part of that person's official duties".

**Questions.**
1. Is an ASL interpretation performed live by a **contract** interpreter a separate copyrightable work, a translation (derivative work) of the speech, or a performance? Who would hold any rights: the interpreter, the contracting agency, or the interpreting company?
2. Does the Commons `PD-USGov-POTUS` tag reasonably cover the interpreter inset, or only the White House's own footage?
3. Do interpreters have **right-of-publicity or likeness** claims if their signing trains a model whose weights are released, even though the video itself is public domain?
4. Are there practical tests (contract terms, Federal Acquisition Regulation (FAR) data-rights clauses such as 52.227-14 or -17) that would settle this per video?

## Already open in O2 (for one consolidated review)

These were raised in `clean_retrain_plan.md` §7 and are listed again here:
- BY-NC-SA weights that admit Sem-Lex, ASL Signbank and SignAvatars data;
- WLASL under C-UDA §5.5 ("Results");
- YouTube-ASL: the authors' OK against the YouTube Terms of Service and DMCA §1201;
- MPIIFaceGaze share-alike in the gaze channels;
- Kaggle asl-signs' no-redistribution rule;
- ASL-LEX's footer NC against the CC BY on its download page;
- MediaPipe Tasks model licences.

**Added from `data_needs_and_sources.md`:**
- ASL Signbank's "5 to 10 percent of the work" sentence: whether it limits non-commercial model training;
- the DailyMoth-70h host's `robots.txt` (`Disallow: /`) against the publisher's documented direct-download links: whether there is any legal significance for a non-crawling fetch;
- the new recording consent form (`commissioned_recordings_plan.md` §3).
