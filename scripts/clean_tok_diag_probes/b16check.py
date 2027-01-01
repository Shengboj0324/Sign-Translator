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
recs=[at[(c,s)] for s,c in zip(read['words']['signs'],read['words']['corpora']) if c=='asllvd-text-v1']
i=315; b0=(i//16)*16
states=[at_rate(conform(load_sample(r,'continuous',cache=cache,fetch=store.get),template),24.) for r in recs[b0:b0+16]]
m=dt.load_tokenizer(store,D.TOKENIZERS['Tc'])[0].eval()
cfg=m.config.motion; lay=diffusion_layout(cfg); off=sum(e[3] for e in lay[:9])
b=collate_multichannel(states); unit=diffusion_targets(cfg,b); j=i-b0; T=int(b.lengths[j])
print('batch T',unit.shape[1],'clip T',T,'pad region abs max',float(unit[j,T:].abs().max()))
single=diffusion_targets(cfg,collate_multichannel([states[j]]))
print('same valid region', float((unit[j,:T]-single[0]).abs().max()))
with torch.no_grad():
  for name,u in (('batch',unit),('row-alone',unit[j:j+1]),('F.pad',F.pad(single,(0,0,0,unit.shape[1]-T)))):
    lat=m.encode(u); q,_,_=m.quantize(lat); rec=m.decode_latents(q,u.shape[1])
    k=j if name=='batch' else 0
    err=(rec[k,:T,off:off+2]-u[k,:T,off:off+2]).abs().mean(-1)
    print(name, 'blink mean %.4f max %.3f'%(float(err.mean()),float(err.max())), 'lh latent norm max', round(float(lat['left_hand'][k].norm(dim=-1).max()),1))
print('--- latent norms on valid tokens vs zero frames, all 411 ASLLVD words')
allst=[at_rate(conform(load_sample(r,'continuous',cache=cache,fetch=store.get),template),24.) for r in recs]
for name in ('d2','Tc','s8c','d2c-2k'):
  mm=dt.load_tokenizer(store,D.TOKENIZERS[name])[0].eval(); mx={}
  with torch.no_grad():
    for s in allst:
      u=diffusion_targets(cfg,collate_multichannel([s])); lat=mm.encode(u)
      for p in lat: mx[p]=max(mx.get(p,0),float(lat[p][0].norm(dim=-1).max()))
    z=mm.encode(torch.zeros(1,40,u.shape[-1]))
  print(name,'valid max',{p:round(v,1) for p,v in mx.items()},'all-zero input max',{p:round(float(v[0].norm(dim=-1).max()),1) for p,v in z.items()})
