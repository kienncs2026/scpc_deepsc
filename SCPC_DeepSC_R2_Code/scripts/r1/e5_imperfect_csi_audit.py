#!/usr/bin/env python3
import argparse,csv,json,os,sys,torch
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT)
from reviewer_revision.config import ChannelConfig
from reviewer_revision.physical_channel import PilotAidedBlockFadingChannel

def main():
 p=argparse.ArgumentParser(); p.add_argument('--out-dir',default='runs/r1/e5_imperfect_csi'); p.add_argument('--samples',type=int,default=10000); p.add_argument('--seed',type=int,default=5200); a=p.parse_args(); os.makedirs(a.out_dir,exist_ok=True); rows=[]
 settings=[('perfect',8,0,0),('estimated',2,2,0),('estimated',4,2,0),('estimated',8,4,0),('estimated',16,4,0),('estimated',8,4,1),('estimated',8,2,2)]
 for mode,npil,bits,delay in settings:
  for snr in [0,5,10,15,20]:
   torch.manual_seed(a.seed+snr+npil*100+bits*1000+delay*10000); cfg=ChannelConfig(channel='Rayleigh',csi_mode=mode,pilot_symbols=npil,feedback_bits=bits,feedback_delay=delay,temporal_rho=.95); C=PilotAidedBlockFadingChannel(cfg); st=C.sample_state(a.samples,float(snr),torch.device('cpu'),torch.float32)
   rows.append({'csi_mode':mode,'pilot_symbols':npil,'feedback_bits':bits,'feedback_delay':delay,'snr_db':snr,'csi_nmse_mean':st.csi_nmse.mean().item(),'feedback_mse_mean':st.feedback_mse.mean().item(),'effective_snr_db_mean':st.effective_snr_db.mean().item()})
 with open(os.path.join(a.out_dir,'channel_state_sensitivity.csv'),'w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
 json.dump({'pass':True,'note':'This file audits CSI quality only. Semantic metrics must be generated with the same ChannelConfig in the full model evaluator.'},open(os.path.join(a.out_dir,'status.json'),'w'),indent=2); print('wrote',len(rows),'rows')
if __name__=='__main__': main()
