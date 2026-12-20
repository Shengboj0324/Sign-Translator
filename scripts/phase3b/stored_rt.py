"""Paired reads of stored D20 forms: tokenizer round trip against its own input (path read + tok-probes v0/v1)."""
import json, sys, random
from pathlib import Path
import numpy as np
REPO = Path.home() / "src/Sign-Translator"
sys.path[:0] = [str(REPO)]
from signtranslator.generation.motion_to_text import corpus_bleu
D = Path("/private/tmp/claude-501/s/211360666117/scratchpad/phase3b/data")
P = "acquisition__2026-10-17-v1__youtube-asl-v1__"
F = dict(blank=P + "round20__path-read__forms__form-blank.json",
         real_mono=P + "round20__path-read__forms__form-real_monocular.json",
         nearest_mono=P + "round20__path-read__forms__form-nearest_monocular.json",
         rt_mono=P + "round20__path-read__forms__form-round_trip_monocular.json",
         rt_two=P + "round20__path-read__forms__form-rt_nearest_two_view.json",
         nearest_two=P + "tok-probes-v0__forms__form-v0_nearest_fill.json")
forms = {k: json.loads((D / v).read_text()) for k, v in F.items()}
ref_signs = forms["blank"]["signs"]
refs = forms["blank"]["references"]
def aligned(f):
    idx = {s: i for i, s in enumerate(f["signs"])}
    order = [idx[s] for s in ref_signs]
    hyp = [f["hypotheses"][i] for i in order]
    nll = np.array([np.mean(f["nll"][i]) if isinstance(f["nll"][i], list) else f["nll"][i] for i in order], float)
    return hyp, nll
A = {k: aligned(f) for k, f in forms.items()}
for k, f in forms.items():
    assert [f["references"][{s: i for i, s in enumerate(f["signs"])}[s]] for s in ref_signs] == refs, k
def bleu(h, idx): return corpus_bleu([h[i] for i in idx], [refs[i] for i in idx])["bleu"]
n = len(refs); rng = np.random.default_rng(0); B = 2000
boots = [rng.integers(0, n, n) for _ in range(B)]
out = {}
for k, (h, nll) in A.items():
    out[k] = dict(bleu=round(bleu(h, range(n)), 3), lik_minus_blank=round(float(np.mean(A["blank"][1] - nll)), 5))
pairs = [("rt_mono", "nearest_mono"), ("rt_mono", "real_mono"), ("nearest_mono", "real_mono"), ("rt_two", "nearest_two")]
for a, b in pairs:
    ha, na = A[a]; hb, nb = A[b]
    db = [bleu(ha, ix) - bleu(hb, ix) for ix in boots]
    dl = nb - na  # likelihood difference a - b (nll lower is better)
    dlb = [float(np.mean(dl[ix])) for ix in boots]
    gap_b = A["blank"][1] - nb
    share = [float(np.mean(dl[ix]) / np.mean(gap_b[ix])) for ix in boots]
    out[f"{a}-{b}"] = dict(bleu=round(bleu(ha, range(n)) - bleu(hb, range(n)), 3), bleu_ci95=[round(float(np.percentile(db, q)), 3) for q in (2.5, 97.5)],
                           lik=round(float(np.mean(dl)), 5), lik_ci95=[round(float(np.percentile(dlb, q)), 5) for q in (2.5, 97.5)],
                           lik_share_of_b_margin_over_blank=round(float(np.mean(dl) / np.mean(gap_b)), 3),
                           share_ci95=[round(float(np.percentile(share, q)), 3) for q in (2.5, 97.5)],
                           sd_per_clip_lik=round(float(np.std(dl, ddof=1)), 5))
print(json.dumps(out, indent=1))
(D.parent / "out/stored_rt.json").write_text(json.dumps(out, indent=1))
