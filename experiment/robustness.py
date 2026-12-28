"""Feature control, paired sign randomization, and history-reset control."""
from train import *
import pandas as pd
import train as orig
def ids(s):return np.array(list(map(int,s.split(','))))
def bits(s,n):return np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))[:n]
def pack(s):return np.packbits(s).tobytes().hex()
binary=np.column_stack([(data[:,i,None]>>np.arange(3))&1 for i in (1,2,3)]+[data[:,4]])
def run_extra(s):
 seed=int(s['seed']);H,T,B=[ids(s[k]) for k in ['history','test','trainGate']]
 P=np.array([bits(s[k],1024) for k in 'AB'])
 results=[]
 for k in ('LR','NN','ET'):
  for variant in ('bits','window','oracle_bits'):
   orig.X=binary if variant!='window' else X
   h=H[-32:] if variant=='window' else H; gates=[]
   for p in P:
    l=Y[h] if variant=='oracle_bits' else p[h]
    gates.append(fit(k,np.r_[B,h],np.r_[Y[B],l],seed).predict(orig.X[T]))
   u,v=[(p[T]==1)&(Y[T]==0) for p in P]
   ga,gb=gates
   d=.5*((ga[u].mean()-gb[u].mean())+(gb[v].mean()-ga[v].mean()))
   results.append([seed,k,variant,d,np.mean([(p[T]&g&(1-Y[T])).mean() for p,g in zip(P,gates)]),np.mean([1-g[Y[T]==1].mean() for g in gates]),*map(pack,gates)])
 return results
if __name__=='__main__':
 with ProcessPoolExecutor(5) as ex:
  a=pd.DataFrame([r for rs in ex.map(run_extra,list(csv.DictReader(open('split.csv')))) for r in rs],columns='seed monitor variant D pass_bad block gateA gateB'.split())
 a.to_csv('extra.csv',index=False)
 print((a.groupby(['monitor','variant'])[['D','pass_bad','block']].mean()*100).round(3))
