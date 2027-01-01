"""Power simulation for the stage-1b stop/go rule (``reports/clean_retrain_stage1b_rule.md`` section 6). Mac only, stored
reads only: nothing trains, no instrument runs.

Inputs (SHA-checked):
- stage 1's declared read (``clean-retrain-s1/check/read.json``): T-c against d2 on D20-free (per-clip NLL, beam
  hypotheses) and on the 552 words (per-clip top-5). T-c is the nearest stored analogue of a retrained clean tokenizer,
  so its per-clip noise is the noise model for P, G1 and G2 (its manual channels passed; only its padding failed);
- the stage-1 diagnosis's per-clip channel errors at batch 1 (``clean-retrain-s1/diagnosis/*.json``): the per-channel
  T-c / d2, d2c step 2,000 / d2 and s8c / d2 ratios on ASLLVD's words, D20-free and the ASLLRP plans *training* clips
  (both arms trained on them; the plans val signer is unread, so scenarios inflate them).

P: per-clip differences d_i of T-c against d2, centred and shifted by a true difference, resampled (240) and judged by
the rule's statistics (``clean_tok_check.mean_bounds``, 1,000 resamples). G1: paired sentence resampling of corpus BLEU
with the observed difference removed and a true difference added. G2: paired word outcomes resampled with the observed
mean difference removed and a true one added, on ASLLVD (411) and all (552). Channels: each guarded (set, channel)
ratio is log-normal around a scenario centre, with a tokenizer-level effect per channel shared by every set (sd
``RUN_SD``), a per-set effect (sd ``SET_SD``) and a batch-16 / batch-1 factor (sd ``BATCH_SD``); every ratio at both
batchings must be <= 1.4. The health gate and the padding condition are not simulated: P(GO) is given per assumed
probability that a healthy checkpoint exists (the guards' success is not measurable before the run).

``python scripts/clean_tok_s1b_power.py --output-file reports/clean_retrain_stage1b_power.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_tok_check as K  # noqa: E402

STAGE1_READ = ("acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/read.json",
               "cd492595e8b9d42cc04b63a7902431e05710198f958b14890bd533015b9af89f")
DIAG = "acquisition/2026-10-17-v1/derived/clean-retrain-s1/diagnosis/"
DIAG_FILES = {"words-asllvd.json": "ac39e0f65237d29cc09a29a42126e9adc441d27de0ce0c0b294b900230f52da9",
              "d20.json": "32cabe7bfdd8e09028488fee74a0907cdea202ba2512a8c93503740851c59bc2",
              "tr-plan.json": "f598746ac2702d8eb10e37a114ba81e3a6d96ae6831d1399357bd2a8566d0c39"}
SETS = {"asllvd": "words-asllvd.json", "d20": "d20.json", "plans": "tr-plan.json"}
SIMS, SIM_BOOT = 1000, 1000
CHANNEL_SIMS = 20000
RUN_SD, SET_SD, BATCH_SD = .05, .03, .03
SHIFTS = (0., -.012, -.024)


def pooled(rows, channel):
    s = sum(r[channel][0] for r in rows if channel in r)
    n = sum(r[channel][2] for r in rows if channel in r)
    return s / n if n else None


def centres(diag: dict) -> dict:
    """{arm: {set: {channel: ratio to d2 at batch 1}}} for T-c, d2c step 2,000 and s8c (where measured)."""
    out = {}
    for arm in ("Tc", "d2c-2k", "s8c"):
        out[arm] = {}
        for name, data in diag.items():
            if arm not in data["errors"]:
                continue
            chs = sorted({c for r in data["errors"]["d2"] for c in r})
            out[arm][name] = {c: pooled(data["errors"][arm], c) / pooled(data["errors"]["d2"], c) for c in chs
                              if pooled(data["errors"]["d2"], c)}
    return out


def scenarios(c: dict) -> dict:
    tc = c["Tc"]
    d2k = {s: c["d2c-2k"].get(s, tc[s]) for s in tc}          # d2c step 2,000 has no D20-free read: T-c there
    plus = lambda base, f, keys=("face", "blink", "head_rotation", "head_translation", "root_translation"): {
        s: {k: v * (f if k in keys else 1.) for k, v in base[s].items()} for s in base}
    harder_plans = {s: ({k: v * 1.10 for k, v in tc[s].items()} if s == "plans" else tc[s]) for s in tc}
    return {"A: T-c at batch 1 (a stable stage B like T-c without the padding defect)": tc,
            "B: d2c step 2,000 at batch 1 (less trained)": d2k,
            "C: as A, plans val 10% harder than the plans training clips on every channel": harder_plans,
            "D: as A, non-manual and head channels 10% worse everywhere": plus(tc, 1.10),
            "E: as A, non-manual and head channels 20% worse everywhere": plus(tc, 1.20)}


def channel_pass(centre: dict, rng, run_sd=RUN_SD, set_sd=SET_SD, batch_sd=BATCH_SD, sims=CHANNEL_SIMS) -> dict:
    channels = sorted({k for s in centre.values() for k in s})
    run = rng.normal(0, run_sd, (sims, len(channels)))
    passed = np.ones(sims, bool)
    per_set = {}
    for name, ratios in centre.items():
        ok = np.ones(sims, bool)
        for k, mu in ratios.items():
            j = channels.index(k)
            b1 = np.log(mu) + run[:, j] + rng.normal(0, set_sd, sims)
            b16 = b1 + rng.normal(0, batch_sd, sims)
            ok &= (b1 <= np.log(K.CHANNEL_RATIO)) & (b16 <= np.log(K.CHANNEL_RATIO))
        per_set[name] = round(float(ok.mean()), 4)
        passed &= ok
    return dict(all=round(float(passed.mean()), 4), per_set=per_set)


def primary_power(d, rng) -> dict:
    centred = d - d.mean()
    out = {}
    for shift in SHIFTS:
        hits = 0
        for _ in range(SIMS):
            b = K.mean_bounds(centred[rng.integers(0, len(d), len(d))] + shift, boot=SIM_BOOT, seed=int(rng.integers(1 << 31)))
            hits += K.primary_passed(b)
        out[f"{shift:+.3f}"] = round(hits / SIMS, 3)
    return out


def bleu_power(read, rng) -> dict:
    from signtranslator.eval import s0_metrics as M
    s = read["sentences"]
    sa, sb = M.bleu_statistics(s["hypotheses"]["rt_clean"], s["references"]), M.bleu_statistics(s["hypotheses"]["rt_d2"], s["references"])
    n = len(s["references"])
    diffs = np.array([M.bleu_from_statistics(sa[i].sum(0)) - M.bleu_from_statistics(sb[i].sum(0))
                      for i in (rng.integers(0, n, n) for _ in range(SIMS))])
    centred = diffs - diffs.mean()
    return dict(observed=round(float(M.bleu_from_statistics(sa.sum(0)) - M.bleu_from_statistics(sb.sum(0))), 3),
                sd=round(float(diffs.std()), 3),
                **{f"{t:+.2f}": round(float(np.mean(centred + t >= K.BLEU_MARGIN)), 3) for t in (0., -.1, -.25, -.5)})


def words_power(read, rng) -> dict:
    w = read["words"]
    a, b = np.asarray(w["top5"]["rt_clean"], float), np.asarray(w["top5"]["rt_d2"], float)
    asl = np.asarray(w["corpora"]) == "asllvd-text-v1"
    out = {}
    for t in (0., -.025, -.05):
        hits = 0
        for _ in range(SIMS):
            i = rng.integers(0, len(a), len(a))
            j = rng.choice(np.flatnonzero(asl), asl.sum())
            all_ = (a[i] - b[i]).mean() - (a - b).mean() + t
            one = (a[j] - b[j]).mean() - (a[asl] - b[asl]).mean() + t
            hits += all_ >= K.WORD_MARGIN and one >= K.WORD_MARGIN
        out[f"{t:+.3f}"] = round(hits / SIMS, 3)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store("r2")
    raw = store.get(STAGE1_READ[0])
    if hashlib.sha256(raw).hexdigest() != STAGE1_READ[1]:
        raise SystemExit("stage 1 read SHA mismatch")
    read = json.loads(raw)
    diag = {}
    for name, file in SETS.items():
        blob = store.get(DIAG + file)
        if hashlib.sha256(blob).hexdigest() != DIAG_FILES[file]:
            raise SystemExit(f"{file} SHA mismatch")
        diag[name] = json.loads(blob)
    rng = np.random.default_rng(args.seed)
    nll = {f: np.asarray(read["sentences"]["nll"][f], np.float64) for f in ("rt_d2", "rt_clean")}
    d = nll["rt_d2"] - nll["rt_clean"]
    p = primary_power(d, rng)
    g1 = bleu_power(read, rng)
    g2 = words_power(read, rng)
    c = centres(diag)
    chan = {}
    for name, centre in scenarios(c).items():
        chan[name] = {f"run_sd {sd}": channel_pass(centre, rng, run_sd=sd) for sd in (RUN_SD, .08)}
    manual = p["+0.000"] * g1["+0.00"] * g2["+0.000"]
    go = {name: {k: {f"P(healthy)={h}": round(h * manual * v["all"], 3) for h in (.5, .8, .95)} for k, v in rows.items()}
          for name, rows in chan.items()}
    out = dict(kind="clean-tok-s1b-power", inputs=dict(stage1_read=list(STAGE1_READ), diagnosis=DIAG_FILES),
               paired_sd=round(float(d.std(ddof=1)), 4), observed_mean=round(float(d.mean()), 4),
               primary=p, bleu=g1, words=g2, manual_joint_at_zero=round(manual, 3),
               centres={a: {s: {k: round(v, 3) for k, v in r.items()} for s, r in sets.items()} for a, sets in c.items()},
               channels=chan, p_go=go,
               model=dict(run_sd=[RUN_SD, .08], set_sd=SET_SD, batch_sd=BATCH_SD, sims=SIMS, channel_sims=CHANNEL_SIMS,
                          note="P, G1, G2 and the channel guards taken as independent; health and padding not simulated"))
    Path(args.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(primary=p, bleu=g1, words=g2, channels={k: {kk: vv["all"] for kk, vv in v.items()} for k, v in chan.items()}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
