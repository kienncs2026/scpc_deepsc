#!/usr/bin/env python3
"""Provenance-enforced adapter for an external R-DeepSC implementation.
Never labels a surrogate as R-DeepSC. The external runner must emit evaluation.csv
with snr_db, exact_match, token_accuracy, bleu1 and a checkpoint/source manifest.
"""
import argparse,csv,hashlib,json,os,subprocess,sys,time

def sha(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 t=p+'.tmp'; json.dump(x,open(t,'w'),indent=2); os.replace(t,p)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--source-root',required=True); ap.add_argument('--runner',required=True); ap.add_argument('--data-root',required=True); ap.add_argument('--out-dir',required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--channel',default='Rayleigh'); ap.add_argument('--paper-doi',default='10.1109/TWC.2024.3381950'); a=ap.parse_args()
 os.makedirs(a.out_dir,exist_ok=True); st=os.path.join(a.out_dir,'status.json'); ev=os.path.join(a.out_dir,'evaluation.csv')
 if os.path.isfile(st) and json.load(open(st)).get('state')=='PASS' and os.path.isfile(ev): print('SKIP PASS'); return
 atomic_json(st,{'state':'RUNNING','seed':a.seed,'started_unix':time.time()})
 runner=os.path.abspath(a.runner); src=os.path.abspath(a.source_root)
 if not os.path.isfile(runner): atomic_json(st,{'state':'BLOCKED','reason':'R-DeepSC runner not found; no surrogate generated.'}); return 2
 manifest={'paper_doi':a.paper_doi,'source_root':src,'runner':runner,'runner_sha256':sha(runner),'seed':a.seed,'channel':a.channel}
 atomic_json(os.path.join(a.out_dir,'provenance.json'),manifest)
 cmd=[sys.executable,runner,'--data-root',a.data_root,'--out-dir',a.out_dir,'--seed',str(a.seed),'--channel',a.channel]
 with open(os.path.join(a.out_dir,'run.log'),'a',encoding='utf-8') as log: rc=subprocess.call(cmd,cwd=src,stdout=log,stderr=subprocess.STDOUT)
 if rc!=0 or not os.path.isfile(ev): atomic_json(st,{'state':'FAIL','return_code':rc,'reason':'external runner failed or evaluation.csv missing'}); return 3
 rows=list(csv.DictReader(open(ev,newline='',encoding='utf-8'))); req={'snr_db','exact_match','token_accuracy','bleu1'}
 if not rows or not req.issubset(rows[0]): atomic_json(st,{'state':'FAIL','reason':'evaluation.csv schema invalid','required':sorted(req)}); return 4
 atomic_json(st,{'state':'PASS','return_code':0,'finished_unix':time.time(),'n_rows':len(rows)}); return 0
if __name__=='__main__': raise SystemExit(main())
