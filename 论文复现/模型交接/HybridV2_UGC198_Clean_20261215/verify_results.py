from pathlib import Path
from collections import Counter,defaultdict
import json, math, hashlib,statistics
read=lambda p:json.loads(Path(p).read_text("utf-8-sig"))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path(__file__).resolve().parent
clean=base/'results'
old=read(clean/'parent.json')
new=read(clean/'test.json')
summ=read(clean/'summary.json')
plan=read(base/'data/plan.json')
progress=read(clean/'progress.json')
assert sha(base/'weights/clean/best.pt')==new['checkpoint']==summ['sha256']
assert sha(base/'weights/parent/best.pt')==old['checkpoint']==summ['parent']
assert sha(base/'train_ugc198_p6.py')==plan['script']
assert old['loss_seed']==new['seed']==42
assert [r['name'] for r in progress]==plan['order']
assert set(plan['order'])=={f for f,v in plan['rows'].items() if v['split']=='train'}
assert all(r['gops']==r['updates']==r['decoded_frames']//4 and r['drops']==0 for r in progress)
def stats(rows):
 return (-10*math.log10(statistics.mean(r['mse'] for r in rows)),statistics.mean(r['lpips'] for r in rows))
by={}
for mode in new['rows']:
 a,b=old['rows'][mode],new['rows'][mode]
 ids=lambda rr:[(v['file'],v['start']) for v in rr]
 assert len(set(ids(a)))==len(a)==len(b)==288 and ids(a)==ids(b)
 assert {v['file'] for v in a}=={f for f,v in plan['rows'].items() if v['split']=='test'}
 for record,rr in [(old,a),(new,b)]:
  s=record['summary'][mode]
  assert abs(s['all_psnr']-stats(rr)[0])<1e-6 and abs(s['all_lpips']-stats(rr)[1])<1e-6
  assert max(v['kbps'] for v in rr)<=1000
  assert sum(v["decoded"] for v in rr)==s['decoded']
 by[mode]={}
 for f in dict.fromkeys(r['file'] for r in a):
  x,y=[[r for r in rr if r['file']==f] for rr in (a,b)]
  assert len(x)==len(y)==12
  u,v=stats(x); m,n=stats(y)
  by[mode][f]=(u,m,m-u,v,n,n-v)

 assert all(all(x[k]==y[k] for k in ('k','m','drops','status')) for x,y in zip(a,b))
 print(mode,'LPIPS wins',sum(v[5]<0 for v in by[mode].values()),'PSNR wins',sum(v[2]>0 for v in by[mode].values()),'of',len(by[mode]))
if '--csv' in __import__('sys').argv:
 import csv
 with (clean/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f)
  w.writerow(['mode','file','psnr_v2','psnr_clean','delta_psnr','lpips_v2','lpips_clean','delta_lpips'])
  for m,data in by.items():
   for name,values in data.items():
    w.writerow([m,name,*[round(v,6) for v in values]])
