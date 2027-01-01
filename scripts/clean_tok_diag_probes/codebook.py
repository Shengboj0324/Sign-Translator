import os,sys,json,torch,numpy as np, torch.nn.functional as F
sys.path[:0]=['scripts','.']
import clean_tok_diag as D
import s2_lib as L, diagnose_tokenizer as dt
from train_text_to_motion import make_store
from evaluate_text_to_motion import at_rate
from signtranslator.data.layout_adapter import conform
from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
from signtranslator.data.multichannel import collate_multichannel
from signtranslator.generation.text_to_motion import diffusion_targets
from pathlib import Path
torch.set_num_threads(1)
store=make_store('r2')
out={}
toks={k:dt.load_tokenizer(store,D.TOKENIZERS[k]) for k in D.TOKENIZERS}
for k,(m,saved) in toks.items():
  m.eval(); row={}
  for part,_ in m.parts:
    c=getattr(m.quantizers[part],'codes'); mass=getattr(m.quantizers[part],'code_mass')
    n=c.norm(dim=-1)  # (Q,C)
    med=n.median(1).values
    row[part]=dict(max_norm_stage=[round(float(x),2) for x in n.max(1).values], median_norm_stage=[round(float(x),2) for x in med],
                   n_over_5x_median=[int((n[q]>5*med[q]).sum()) for q in range(n.shape[0])],
                   low_mass=[int((mass[q]<1e-3).sum()) for q in range(n.shape[0])])
  out[k]=row
  print(k, {p:(r['max_norm_stage'][:3], r['median_norm_stage'][:3], r['n_over_5x_median']) for p,r in row.items()})
# the padded-token code for the catastrophic clip
emix=L.load_manifest_at(store,L.EVAL_MIX,L.EVAL_MIX_SHA)
cache=ContentCache(Path(sys.argv[1]),4*2**30)
template=load_sample(next(r for r in emix['records'] if r.get('corpus')==L.H2S and r.get('partition')=='train'),'continuous',cache=cache,fetch=store.get)
at={(r['corpus'],r['sign']):r for r in emix['records'] if r.get('partition')=='val'}
st=at_rate(conform(load_sample(at[('rit-text-r6','rit-sign_82566')],'continuous',cache=cache,fetch=store.get),template),24.)
m=toks['Tc'][0]; b=collate_multichannel([st]); unit=diffusion_targets(m.config.motion,b)
with torch.no_grad():
  for p in (1,2):
    u=F.pad(unit,(0,0,0,p)); lat=m.encode(u); q,codes,_=m.quantize(lat)
    P=len(m.parts); T=unit.shape[1]
    for pi,(part,_) in enumerate(m.parts):
      cs=[int(codes[0,T,qq*P+pi]) for qq in range(m.config.stages)]
      norms=[round(float(m.quantizers[part].codes[qq,c].norm()),2) for qq,c in enumerate(cs)]
      print('pad',p,part,'latent norm at pad token',round(float(lat[part][0,T].norm()),2),'|q|',round(float(q[part][0,T].norm()),2),'code norms',norms)
json.dump(out,open(sys.argv[2],'w'))
