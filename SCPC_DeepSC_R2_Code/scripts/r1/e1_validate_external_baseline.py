#!/usr/bin/env python3
import argparse,csv,json,os,sys
REQ={'method','seed','channel','snr_db','exact_match','token_accuracy','bleu1','data_split_id','channel_protocol_id','parameter_count'}
def main():
 p=argparse.ArgumentParser(description='Validate imported R-DeepSC results before merging into R1 tables.'); p.add_argument('csv'); p.add_argument('--out',default='runs/r1/e1_rdeepsc_validation.json'); a=p.parse_args()
 rows=list(csv.DictReader(open(a.csv,newline=''))); missing=sorted(REQ-set(rows[0] if rows else [])); errors=[]
 if missing: errors.append('missing columns: '+','.join(missing))
 if rows:
  seeds={int(r['seed']) for r in rows}; snrs={float(r['snr_db']) for r in rows}; methods={r['method'] for r in rows}
  if seeds!={42,43,44,45,46}: errors.append(f'seeds={sorted(seeds)} expected 42..46')
  if snrs!={0.,5.,10.,15.,20.}: errors.append(f'snrs={sorted(snrs)}')
  if len({r['data_split_id'] for r in rows})!=1: errors.append('multiple data_split_id values')
  if len({r['channel_protocol_id'] for r in rows})!=1: errors.append('multiple channel_protocol_id values')
  if not any('R-DeepSC' in m or 'RDeepSC' in m for m in methods): errors.append('method is not identified as R-DeepSC')
 out={'pass':not errors,'errors':errors,'rows':len(rows),'provenance_required':['repository_or_commit','checkpoint_source','implementation_deviations']}; os.makedirs(os.path.dirname(a.out),exist_ok=True); json.dump(out,open(a.out,'w'),indent=2); print(json.dumps(out,indent=2)); sys.exit(0 if out['pass'] else 2)
if __name__=='__main__': main()
