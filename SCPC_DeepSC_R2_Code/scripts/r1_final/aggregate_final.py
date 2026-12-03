#!/usr/bin/env python3
import argparse,csv,json,os,statistics,math
ap=argparse.ArgumentParser(); ap.add_argument('--rdeepsc-root',required=True); ap.add_argument('--awgn-audit',required=True); ap.add_argument('--out-dir',required=True); a=ap.parse_args(); os.makedirs(a.out_dir,exist_ok=True)
rows=[]
if os.path.isdir(a.rdeepsc_root):
 for d in sorted(os.listdir(a.rdeepsc_root)):
  p=os.path.join(a.rdeepsc_root,d,'evaluation.csv'); s=os.path.join(a.rdeepsc_root,d,'status.json')
  if os.path.isfile(p) and os.path.isfile(s) and json.load(open(s)).get('state')=='PASS':
   for r in csv.DictReader(open(p,newline='',encoding='utf-8')): rows.append({'run':d,**r})
if rows:
 with open(os.path.join(a.out_dir,'rdeepsc_all_evaluations.csv'),'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 sums=[]
 for snr in sorted({float(r['snr_db']) for r in rows}):
  rr=[r for r in rows if float(r['snr_db'])==snr]
  for m in ('exact_match','token_accuracy','bleu1'):
   x=[float(r[m]) for r in rr]; sums.append({'snr_db':snr,'metric':m,'n':len(x),'mean':statistics.mean(x),'std':statistics.stdev(x) if len(x)>1 else float('nan')})
 with open(os.path.join(a.out_dir,'rdeepsc_multi_seed_summary.csv'),'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=sums[0].keys()); w.writeheader(); w.writerows(sums)
blocked=not bool(rows); audit=json.load(open(a.awgn_audit)) if os.path.isfile(a.awgn_audit) else {}
json.dump({'rdeepsc_blocked':blocked,'rdeepsc_n_evaluation_rows':len(rows),'awgn_best_checkpoint_audit_pass':audit.get('all_reporting_checkpoints_valid',False),'ready_to_lock_r1':(not blocked) and audit.get('all_reporting_checkpoints_valid',False)},open(os.path.join(a.out_dir,'final_gate.json'),'w'),indent=2)
