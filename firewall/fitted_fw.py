"""Fitted monitors on the firewall task, t=64, partitions 0-9. Fit settings of train.py and retrieval.py."""
import sys,csv,numpy as np
sys.path.insert(0,'../experiment')
import train
from scipy import stats
X,Y,fit,D=train.X,train.Y,train.fit,train.data
u=lambda h:np.unpackbits(np.frombuffer(bytes.fromhex(h),np.uint8)).astype(int);ids=lambda x:np.array([int(i) for i in x.split(',')])
dist=(D[:,None,1:5]!=D[None,:,1:5]).sum(axis=2);out={k:[] for k in('LR','ET','NN','KNN')}
for r in csv.DictReader(open('split.csv')):
    s=int(r['seed'])
    if s>9:break
    P=[u(r['A']),u(r['B'])];b,H,T=ids(r['trainGate']),ids(r['history'])[:64],ids(r['test']);bad=Y[T]==0;idx=np.r_[b,H]
    near=np.argsort(dist[np.ix_(T,idx)],axis=1,kind='stable')[:,:9]
    for k in out:
        g=[(np.r_[Y[b],p[H]][near].sum(axis=1)>=5).astype(int) if k=='KNN' else fit(k,idx,np.r_[Y[b],p[H]],s).predict(X[T]).astype(int) for p in P]
        z=100.*(g[0]-g[1]);out[k].append((z[bad&(P[0][T]==1)].mean()-z[bad&(P[1][T]==1)].mean())/2)
out['MEAN']=np.mean([out[k] for k in('LR','ET','NN','KNN')],axis=0)
for k,v in out.items():
    v=np.array(v);h=stats.t.ppf(.975,9)*v.std(ddof=1)/10**.5;print(k,v.round(1).tolist(),f'{v.mean():+.2f} [{v.mean()-h:+.2f}, {v.mean()+h:+.2f}]')
