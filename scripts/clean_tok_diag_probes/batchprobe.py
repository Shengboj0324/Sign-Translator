import os,sys,json,torch,numpy as np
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
emix=L.load_manifest_at(store,L.EVAL_MIX,L.EVAL_MIX_SHA)
cache=ContentCache(Path(sys.argv[1]),4*2**30)
template=load_sample(next(r for r in emix['records'] if r.get('corpus')==L.H2S and r.get('partition')=='train'),'continuous',cache=cache,fetch=store.get)
read=json.loads(store.get(D.READ[0]))
at={(r['corpus'],r['sign']):r for r in emix['records'] if r.get('partition')=='val'}
recs=[at[(c,s)] for s,c in zip(read['words']['signs'],read['words']['corpora']) if c=='rit-text-r6']
i=[r['sign'] for r in recs].index('rit-sign_82566'); b0=(i//16)*16
batch=recs[b0:b0+16]; states=[at_rate(conform(load_sample(r,'continuous',cache=cache,fetch=store.get),template),24.) for r in batch]
print('index',i,'batch start',b0,'lengths',[len(s.timestamps) for s in states])
m=dt.load_tokenizer(store,D.TOKENIZERS['Tc'])[0].eval()
e16=D.per_example_errors(m,states,16); e1=D.per_example_errors(m,states,1)
for r,a,b in zip(batch,e16,e1): print(r['sign'],round(a['face'][0]/a['face'][2],4),round(b['face'][0]/b['face'][2],4))
b=collate_multichannel(states); unit=diffusion_targets(m.config.motion,b)
print('unit absmax per example',unit.abs().amax((1,2)).tolist())
print('any nonfinite in raw channel values', {n:bool((~torch.isfinite(c.values)).any()) for n,c in b.channels.items()})
print('frame_valid sums',b.frame_valid.sum(1).tolist(), 'lengths', b.lengths.tolist())
