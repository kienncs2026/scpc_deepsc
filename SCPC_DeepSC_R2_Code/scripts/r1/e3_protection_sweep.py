#!/usr/bin/env python3
import argparse,csv,json,os,subprocess,sys
ALPHAS=[0.1,0.2,0.3,0.4,0.5]; LAMBDAS=[0.0,0.005,0.01,0.02,0.05]
def main():
 p=argparse.ArgumentParser(); p.add_argument('--runner',help='Executable accepting --alpha --lambda-protection --seed --out-dir'); p.add_argument('--out-dir',default='runs/r1/e3_protection_sweep'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args(); os.makedirs(a.out_dir,exist_ok=True)
 manifest=[]
 for seed in range(42,47):
  for alpha in ALPHAS:
   for lam in LAMBDAS:
    od=os.path.join(a.out_dir,f'a{alpha}_lp{lam}_seed{seed}'); cmd=[a.runner or 'MISSING_PROTECTION_RUNNER','--alpha',str(alpha),'--lambda-protection',str(lam),'--seed',str(seed),'--out-dir',od]; manifest.append({'seed':seed,'alpha':alpha,'lambda_protection':lam,'out_dir':od,'command':' '.join(cmd)})
 with open(os.path.join(a.out_dir,'sweep_manifest.csv'),'w',newline='') as f: w=csv.DictWriter(f,fieldnames=manifest[0]); w.writeheader(); w.writerows(manifest)
 if not a.runner:
  status={'pass':False,'blocked':True,'reason':'Uploaded v6 code contains no transmitter semantic-protection module. Supply the legacy/full SCPC runner; results must not be fabricated.'}; json.dump(status,open(os.path.join(a.out_dir,'BLOCKED.json'),'w'),indent=2); print(json.dumps(status,indent=2)); return 2
 if not a.dry_run:
  for r in manifest: subprocess.run(r['command'].split(),check=True)
 return 0
if __name__=='__main__': raise SystemExit(main())
