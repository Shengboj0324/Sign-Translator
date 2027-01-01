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
read=json.loads(store.get(D.READ[0]))
at={(r['corpus'],r['sign']):r for r in emix['records'] if r.get('partition')=='val'}
recs=[at[(c,s)] for s,c in zip(read['words']['signs'],read['words']['corpora'])]
rng=np.random.default_rng(1); pick=sorted(rng.choice(len(recs),60,replace=False))
names=[recs[i] for i in pick]+[at[('rit-text-r6','rit-sign_82566')],at[('rit-text-r6','rit-sign_239595')]]
states=[at_rate(conform(load_sample(r,'continuous',cache=cache,fetch=store.get),template),24.) for r in names]
toks={k:dt.load_tokenizer(store,D.TOKENIZERS[k])[0].eval() for k in ('d2','Tc','s8c','d2c-2k')}
cfg=toks['d2'].config.motion; lay=diffusion_layout(cfg)
PADS=(0,1,2,3,4,5,6,7,8,12,16,24,32)
res={k:{p:{} for p in PADS} for k in toks}
with torch.no_grad():
  for s in states:
    b=collate_multichannel([s]); unit=diffusion_targets(cfg,b); T=unit.shape[1]
    for k,m in toks.items():
      for p in PADS:
        u=F.pad(unit,(0,0,0,p)); lat=m.encode(u); q,_,_=m.quantize(lat); rec=m.decode_latents(q,u.shape[1])[:, :T]
        off=0
        for e in lay:
          name,w=e[0],e[3]
          v=b.channels[name].valid.any(-1)&b.frame_valid if name in b.channels else b.frame_valid
          if v.any():
            err=(rec[...,off:off+w]-unit[...,off:off+w]).abs().mean(-1)[v]
            a=res[k][p].setdefault(name,[0.,0]); a[0]+=float(err.sum()); a[1]+=int(v.sum())
          off+=w
for k in toks:
  print(k)
  for ch in ('face','blink','right_hand','body'):
    print('  ',ch,[round(res[k][p][ch][0]/res[k][p][ch][1],4) for p in PADS])
json.dump({k:{str(p):v for p,v in d.items()} for k,d in res.items()},open(sys.argv[2],'w'))
