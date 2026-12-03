#!/usr/bin/env python3
"""R1 completion orchestrator: E1 R-DeepSC + E3 full-SCPC sweep.
Never fabricates missing implementations. Every run is atomic, resumable and status-tagged.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path

SEEDS=[42,43,44,45,46]; SNRS=[0,5,10,15,20]
ALPHAS=[0.1,0.2,0.3,0.4,0.5]; LAMS=[0.0,0.005,0.01,0.02,0.05]

def dump(p,obj):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); os.replace(t,p)
def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def run_atomic(cmd, outdir, required):
 out=Path(outdir); out.mkdir(parents=True,exist_ok=True); status=out/'status.json'
 if status.exists():
  try:
   s=json.loads(status.read_text())
   if s.get('state')=='PASS' and all((out/x).exists() for x in required): return 'SKIP'
  except Exception: pass
 dump(status,{'state':'RUNNING','command':cmd,'started_unix':time.time()})
 log=out/'run.log'
 with log.open('a',encoding='utf8') as f:
  rc=subprocess.call(cmd,shell=True,stdout=f,stderr=subprocess.STDOUT)
 ok=rc==0 and all((out/x).exists() for x in required)
 dump(status,{'state':'PASS' if ok else 'FAIL','return_code':rc,'command':cmd,'required':required,'finished_unix':time.time()})
 return 'PASS' if ok else 'FAIL'

def e1(args):
 root=Path(args.out)/'e1_rdeepsc'; root.mkdir(parents=True,exist_ok=True)
 if not args.rdeepsc_cmd:
  dump(root/'BLOCKED.json',{'state':'BLOCKED','reason':'Cần implementation R-DeepSC có provenance. Không tạo kết quả thay thế.'}); return False
 rows=[]
 for seed in SEEDS:
  od=root/f'seed{seed}'
  cmd=args.rdeepsc_cmd.format(seed=seed,out_dir=shlex.quote(str(od)),data_root=shlex.quote(args.data_root),baseline_root=shlex.quote(args.baseline_root))
  state=run_atomic(cmd,od,['evaluation.csv','run_config.json'])
  rows.append((seed,state))
 with (root/'run_status.csv').open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['seed','state']); w.writerows(rows)
 return all(x[1] in ('PASS','SKIP') for x in rows)

def e3(args):
 root=Path(args.out)/'e3_full_scpc'; root.mkdir(parents=True,exist_ok=True)
 if not args.scpc_cmd:
  dump(root/'BLOCKED.json',{'state':'BLOCKED','reason':'Cần full-SCPC transmitter-protection runner. Gói v6 không chứa khối này; không tái tạo kết quả bằng giả định.'}); return False
 manifest=[]; ok=True
 # stage A: seed42 full grid; stage B remaining seeds only after user selects candidate(s)
 seeds=SEEDS if args.e3_all_seeds else [42]
 for seed in seeds:
  for alpha in ALPHAS:
   for lam in LAMS:
    tag=f'a{alpha:g}_lp{lam:g}_seed{seed}'; od=root/tag
    cmd=args.scpc_cmd.format(alpha=alpha,lambda_prot=lam,scale_min=args.scale_min,seed=seed,out_dir=shlex.quote(str(od)),data_root=shlex.quote(args.data_root),baseline_root=shlex.quote(args.baseline_root))
    state=run_atomic(cmd,od,['evaluation.csv','training_status.json','run_config.json'])
    manifest.append([seed,alpha,lam,args.scale_min,state,str(od)]); ok &= state in ('PASS','SKIP')
 with (root/'sweep_status.csv').open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['seed','alpha','lambda_prot','scale_min','state','out_dir']); w.writerows(manifest)
 return ok

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--data-root',required=True); p.add_argument('--baseline-root',required=True); p.add_argument('--out',default='runs/r1_finish')
 p.add_argument('--rdeepsc-cmd',help='Command template with {seed} {out_dir} {data_root} {baseline_root}')
 p.add_argument('--scpc-cmd',help='Command template with {alpha} {lambda_prot} {scale_min} {seed} {out_dir} {data_root} {baseline_root}')
 p.add_argument('--scale-min',type=float,default=0.5); p.add_argument('--e3-all-seeds',action='store_true'); p.add_argument('--only',choices=['e1','e3','all'],default='all')
 a=p.parse_args(); Path(a.out).mkdir(parents=True,exist_ok=True)
 summary={}
 if a.only in ('e1','all'): summary['E1_RDeepSC']='PASS' if e1(a) else 'BLOCKED_OR_FAIL'
 if a.only in ('e3','all'): summary['E3_SCPC']='PASS' if e3(a) else 'BLOCKED_OR_FAIL'
 dump(Path(a.out)/'completion_status.json',summary); print(json.dumps(summary,indent=2)); return 0 if all(v=='PASS' for v in summary.values()) else 2
if __name__=='__main__': raise SystemExit(main())
