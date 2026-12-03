#!/usr/bin/env python3
import argparse,csv,json,math,os,sys
import torch
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0,ROOT)
from reviewer_revision.config import ChannelConfig
from reviewer_revision.physical_channel import PilotAidedBlockFadingChannel

def main():
 p=argparse.ArgumentParser(); p.add_argument('--out-dir',default='runs/r1/cp0_phy_audit'); p.add_argument('--samples',type=int,default=20000); p.add_argument('--seed',type=int,default=4200); a=p.parse_args(); os.makedirs(a.out_dir,exist_ok=True)
 torch.manual_seed(a.seed); rows=[]
 for ch in ['AWGN','Rayleigh']:
  for snr in [0,5,10,15,20]:
   cfg=ChannelConfig(channel=ch,target_power=1.0,pilot_symbols=8,csi_mode='perfect',feedback_bits=0)
   C=PilotAidedBlockFadingChannel(cfg); B=min(a.samples,5000); reps=math.ceil(a.samples/B); vals=[]
   for _ in range(reps):
    x=torch.randn(B,30,16); st=C.sample_state(B,float(snr),x.device,x.dtype); ob=C.transmit(x,st)
    vals.append((ob.tx_power.mean().item(), st.h_true.abs().square().mean().item(), st.effective_snr_db.mean().item(), st.noise_std.mean().item()))
   n=len(vals); row={'channel':ch,'snr_db':snr,'tx_power_mean':sum(v[0] for v in vals)/n,'mean_h2':sum(v[1] for v in vals)/n,'effective_snr_db_mean':sum(v[2] for v in vals)/n,'noise_std_mean':sum(v[3] for v in vals)/n}
   row['power_pass']=abs(row['tx_power_mean']-1.0)<5e-4; row['fading_power_pass']= (ch=='AWGN' and abs(row['mean_h2']-1)<1e-6) or (ch=='Rayleigh' and abs(row['mean_h2']-1)<0.06); rows.append(row)
 with open(os.path.join(a.out_dir,'phy_audit.csv'),'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
 summary={'all_power_pass':all(r['power_pass'] for r in rows),'all_fading_power_pass':all(r['fading_power_pass'] for r in rows),'note':'Rayleigh mean effective SNR in dB is not expected to equal nominal SNR because E[10log10(|h|^2)] != 0.'}
 json.dump(summary,open(os.path.join(a.out_dir,'cp0_status.json'),'w'),indent=2); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
