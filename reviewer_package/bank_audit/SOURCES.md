# Sources of the word-check videos

- **Recordings:** DailyMoth-70h (Rust et al., ACL 2024), from The Daily Moth news. CC BY-NC 4.0: non-commercial research only. Only
  training-safe episodes appear: none of the dataset's validation or test episodes, nor any episode broadcast on one of their days.
- **Words and spans:** the DailyMoth news word bank (`reports/dm_news_bank_build.md`). A recurrence spotter chose the span from the
  signer's own repeated signing. No sign recogniser, back-translator or other reader chose or scored it.
- **Avatar:** RC0's renderer (`scripts/render_avatar.py`, code digest `5ea19db3…`, Blender 5.3.0, 768 px), applied to the word's
  medoid exemplar with RC0's finger filter (5 Hz, order 4), as candidate v7 would compose it.
- **Stored renders:** R2 `renders/dm-bank-audit-2026-12-31/` with `INDEX.json`: every file's bytes and SHA-256, and the source keys.
