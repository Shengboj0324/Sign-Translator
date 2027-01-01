"""Report-only probe: is T-c's batch-shape dependence a float32 effect, and does the one-frame explosion survive float64?"""
import sys, json, hashlib, torch, torch.nn.functional as F
sys.path[:0] = ['scripts', '.']
import clean_tok_diag as D
import s2_lib as L, diagnose_tokenizer as dt
from pathlib import Path
from train_text_to_motion import make_store
from evaluate_text_to_motion import at_rate
from signtranslator.data.layout_adapter import conform
from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
from signtranslator.data.multichannel import collate_multichannel
from signtranslator.generation.text_to_motion import diffusion_targets, diffusion_layout
torch.set_num_threads(1)
store = make_store('r2')
for k in ('d2c-2k', 's8c-6k'):
    print(k, D.TOKENIZERS[k], hashlib.sha256(store.get(D.TOKENIZERS[k])).hexdigest())
emix = L.load_manifest_at(store, L.EVAL_MIX, L.EVAL_MIX_SHA)
cache = ContentCache(Path(sys.argv[1]), 4 * 2 ** 30)
template = load_sample(next(r for r in emix['records'] if r.get('corpus') == L.H2S and r.get('partition') == 'train'), 'continuous', cache=cache, fetch=store.get)
read = json.loads(store.get(D.READ[0]))
at = {(r['corpus'], r['sign']): r for r in emix['records'] if r.get('partition') == 'val'}
recs = [at[(c, s)] for s, c in zip(read['words']['signs'], read['words']['corpora']) if c == 'asllvd-text-v1']
m = dt.load_tokenizer(store, D.TOKENIZERS['Tc'])[0].eval()
cfg = m.config.motion; lay = diffusion_layout(cfg)
offs = {}; o = 0
for e in lay: offs[e[0]] = (o, e[3]); o += e[3]
def err(model, u, k, T, ch):
    with torch.no_grad():
        lat = model.encode(u); q, _, _ = model.quantize(lat); rec = model.decode_latents(q, u.shape[1])
    a, w = offs[ch]; e = (rec[k, :T, a:a + w] - u[k, :T, a:a + w]).abs().mean(-1)
    return round(float(e.mean()), 4), round(float(e.max()), 3)
i = 315; b0 = (i // 16) * 16
states = [at_rate(conform(load_sample(r, 'continuous', cache=cache, fetch=store.get), template), 24.) for r in recs[b0:b0 + 16]]
b = collate_multichannel(states); unit = diffusion_targets(cfg, b); j = i - b0; T = int(b.lengths[j])
m64 = dt.load_tokenizer(store, D.TOKENIZERS['Tc'])[0].eval().double()
print('clip 315 blink (mean, max): float32 batch', err(m, unit, j, T, 'blink'), 'float32 alone', err(m, unit[j:j + 1], 0, T, 'blink'),
      'float64 batch', err(m64, unit.double(), j, T, 'blink'), 'float64 alone', err(m64, unit[j:j + 1].double(), 0, T, 'blink'))
st = at_rate(conform(load_sample(at[('rit-text-r6', 'rit-sign_82566')], 'continuous', cache=cache, fetch=store.get), template), 24.)
u1 = diffusion_targets(cfg, collate_multichannel([st])); T1 = u1.shape[1]
for p in (0, 1, 2):
    print('rit-sign_82566 pad', p, 'face float32', err(m, F.pad(u1, (0, 0, 0, p)), 0, T1, 'face'), 'float64', err(m64, F.pad(u1, (0, 0, 0, p)).double(), 0, T1, 'face'))
