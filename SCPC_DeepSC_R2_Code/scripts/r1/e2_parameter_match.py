#!/usr/bin/env python3
import argparse,csv,os,sys,torch
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT)
from models.transceiver import DeepSC

def count(vocab,L,d,dff,h):
 if d%h: return None
 m=DeepSC(L,vocab,vocab,30,30,d,h,dff,0.1); return sum(p.numel() for p in m.parameters())
def main():
 p=argparse.ArgumentParser(); p.add_argument('--vocab-size',type=int,required=True); p.add_argument('--target-params',type=int,required=True); p.add_argument('--tolerance',type=float,default=.02); p.add_argument('--out',default='runs/r1/e2_parameter_match/candidates.csv'); a=p.parse_args(); rows=[]
 for L in [4,5,6,7,8]:
  for d in [128,144,160,176,192,224,256]:
   for dff in [512,640,768,896,1024,1280]:
    for h in [4,8]:
     n=count(a.vocab_size,L,d,dff,h)
     if n is None: continue
     rel=abs(n-a.target_params)/a.target_params
     rows.append({'num_layers':L,'d_model':d,'dff':dff,'num_heads':h,'params':n,'relative_error':rel,'within_tolerance':rel<=a.tolerance})
 rows.sort(key=lambda r:r['relative_error']); os.makedirs(os.path.dirname(a.out),exist_ok=True); w=csv.DictWriter(open(a.out,'w',newline=''),fieldnames=rows[0]); w.writeheader(); w.writerows(rows[:100]); print(rows[0])
if __name__=='__main__': main()
