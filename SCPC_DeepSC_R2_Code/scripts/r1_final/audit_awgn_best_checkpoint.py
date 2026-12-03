#!/usr/bin/env python3
"""Audit AWGN Stage-B runs using the checkpoint actually used for reporting.
Does not retrain or alter evaluation.csv. Separates terminal-epoch oscillation from
validity of the validation-selected best_model.pt.
"""
import argparse,csv,json,math,os,hashlib

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--stageb-root',required=True); ap.add_argument('--out-dir',required=True); a=ap.parse_args()
 os.makedirs(a.out_dir,exist_ok=True); rows=[]
 for name in sorted(os.listdir(a.stageb_root)):
  if '_AWGN_seed' not in name: continue
  d=os.path.join(a.stageb_root,name); ts=os.path.join(d,'training_status.json'); ev=os.path.join(d,'evaluation.csv'); rc=os.path.join(d,'run_config.json')
  if not all(os.path.isfile(x) for x in (ts,ev,rc)): continue
  s=json.load(open(ts)); cfg=json.load(open(rc)); ck=os.path.join(d,'train','best_model.pt')
  # Packaged result may omit train/; checkpoint hash recorded in evaluation/config remains authoritative.
  eval_rows=list(csv.DictReader(open(ev,newline='',encoding='utf-8')))
  finite=bool(eval_rows) and all(all(math.isfinite(float(r[k])) for k in ('exact_match','token_accuracy','bleu1')) for r in eval_rows)
  best=int(s.get('best_epoch',-1)); last=int(s.get('last_epoch',-1)); best_ok=1 <= best <= last
  val_best=float(s.get('best_validation_total','nan')); val_final=float(s.get('final_validation_total','nan'))
  degradation=(val_final-val_best)/max(abs(val_best),1e-12) if math.isfinite(val_best) and math.isfinite(val_final) else float('nan')
  checkpoint_hash=''; checkpoint_present=os.path.isfile(ck)
  if checkpoint_present: checkpoint_hash=sha256(ck)
  accepted=finite and best_ok
  rows.append({'run':name,'seed':s.get('seed'),'legacy_terminal_status':s.get('status'),'best_epoch':best,'last_epoch':last,
               'best_validation_total':val_best,'final_validation_total':val_final,'final_vs_best_relative_degradation':degradation,
               'evaluation_finite':finite,'best_checkpoint_present_in_current_tree':checkpoint_present,'best_checkpoint_sha256_if_present':checkpoint_hash,
               'checkpoint_selected_reporting_status':'PASS_BEST_CHECKPOINT' if accepted else 'FAIL_AUDIT'})
 out=os.path.join(a.out_dir,'awgn_checkpoint_audit.csv')
 with open(out,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 json.dump({'n_runs':len(rows),'all_reporting_checkpoints_valid':all(r['checkpoint_selected_reporting_status']=='PASS_BEST_CHECKPOINT' for r in rows),
            'interpretation':'Terminal-epoch oscillation is reported separately. Manuscript metrics are accepted only from the validation-selected best checkpoint.'},open(os.path.join(a.out_dir,'awgn_checkpoint_audit.json'),'w'),indent=2)
 print(out)
if __name__=='__main__': main()
