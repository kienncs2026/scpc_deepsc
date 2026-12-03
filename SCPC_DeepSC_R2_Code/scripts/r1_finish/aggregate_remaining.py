#!/usr/bin/env python3
import argparse,csv,json,math
from pathlib import Path
import statistics as st
REQ=['method','seed','channel','snr_db','exact_match','token_accuracy','bleu1']
def read_eval(root):
 rows=[]
 for p in Path(root).rglob('evaluation.csv'):
  with p.open(newline='') as f:
   for r in csv.DictReader(f):
    if all(k in r for k in REQ): rows.append(r)
 return rows
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out',default=None); a=ap.parse_args(); out=Path(a.out or Path(a.root)/'aggregate'); out.mkdir(parents=True,exist_ok=True)
 rows=read_eval(a.root)
 with (out/'all_evaluations.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=REQ); w.writeheader(); w.writerows([{k:r[k] for k in REQ} for r in rows])
 groups={}
 for r in rows:
  key=(r['method'],r['channel'],float(r['snr_db']))
  groups.setdefault(key,[]).append(r)
 fields=['method','channel','snr_db','n_seed','exact_match_mean','exact_match_std','token_accuracy_mean','token_accuracy_std','bleu1_mean','bleu1_std']
 with (out/'multi_seed_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for (m,c,snr),rs in sorted(groups.items()):
   d={'method':m,'channel':c,'snr_db':snr,'n_seed':len({r['seed'] for r in rs})}
   for k in ['exact_match','token_accuracy','bleu1']:
    x=[float(r[k]) for r in rs]; d[k+'_mean']=st.mean(x); d[k+'_std']=st.stdev(x) if len(x)>1 else 0.0
   w.writerow(d)
 status={'rows':len(rows),'groups':len(groups),'pass':bool(rows)}; (out/'aggregate_status.json').write_text(json.dumps(status,indent=2)); print(json.dumps(status,indent=2))
if __name__=='__main__': main()
