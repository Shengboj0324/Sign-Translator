import os,sys,json,torch,numpy as np, torch.nn.functional as F
sys.path[:0]=['scripts','.']
import clean_tok_diag as D
import s2_lib as L, diagnose_tokenizer as dt
from train_text_to_motion import make_store
from evaluate_text_to_motion import at_rate
from signtranslator.data.layout_adapter import conform
from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
from signtranslator.data.multichannel import collate_multichannel
from signtranslator.generation.text_to_motion import diffusion_targets, diffusion_layout
from pathlib import Path
torch.set_num_threads(1)
store=make_store('r2')
emix=L.load_manifest_at(store,L.EVAL_MIX,L.EVAL_MIX_SHA)
cache=ContentCache(Path(sys.argv[1]),4*2**30)
template=load_sample(next(r for r in emix['records'] if r.get('corpus')==L.H2S and r.get('partition')=='train'),'continuous',cache=cache,fetch=store.get)
at={(r['corpus'],r['sign']):r for r in emix['records'] if r.get('partition')=='val'}
st=at_rate(conform(load_sample(at[('rit-text-r6','rit-sign_82566')],'continuous',cache=cache,fetch=store.get),template),24.)
b=collate_multichannel([st]); 
for k in ('d2','Tc','s8c','d2c-2k'):
  m=dt.load_tokenizer(store,D.TOKENIZERS[k])[0].eval()
  unit=diffusion_targets(m.config.motion,b); T=unit.shape[1]
  lay=diffusion_layout(m.config.motion); fo=[ (e[0]) for e in lay]
  off=sum(e[3] for e in lay[:6]); w=52
  row=[]
  with torch.no_grad():
    for p in range(0,12):
      u=F.pad(unit,(0,0,0,p)); lat=m.encode(u); q,codes,_=m.quantize(lat); rec=m.decode_latents(q,u.shape[1])[:, :T]
      err=(rec[...,off:off+w]-unit[...,off:off+w]).abs().mean(-1)
      row.append((p,round(float(err.mean()),4), round(float(err.max()),3), int(err[0].argmax())))
  print(k,row)
