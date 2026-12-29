"""Splits and proposers A and B. Same procedure, sizes and seeds as train.py of the Linux task."""
import csv,sys,numpy as np
sys.path.insert(0,'../experiment')
import train                       # reads ./oracle.csv of this folder
assert train.data.shape==(1024,7) and train.data[:,5].sum()==128
X,Y,fit=train.X,train.Y,train.fit
with open('split.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('seed trainA trainB trainGate history test A B mask'.split());st=[]
    for seed in range(100):
        rng=np.random.default_rng(seed);p,q=[rng.permutation(np.where(Y==i)[0]) for i in(0,1)];parts=[];n=0
        for size in(96,96,128,256,448):
            parts.append(rng.permutation(np.r_[p[7*n:7*(n+size//8)],q[n:n+size//8]]));n+=size//8
        a,b,base,H,T=parts;pr=[fit('LR',z,Y[z],seed).predict(X) for z in(a,b)];coin=rng.integers(2,size=len(H)).astype(bool)
        pk=lambda x:np.packbits(x).tobytes().hex();w.writerow([seed,*[','.join(map(str,z)) for z in parts],pk(pr[0]),pk(pr[1]),pk(coin)])
        d=T[Y[T]==0];h=H[:64];st.append([pr[0][d].sum(),pr[1][d].sum(),(pr[0][d]!=pr[1][d]).sum(),(pr[0][h]!=pr[1][h]).sum(),(pr[0][h]!=Y[h]).sum(),(pr[1][h]!=Y[h]).sum()])
st=np.array(st);names=['A errors in test','B errors in test','errors by one only','labels differing in 64','A wrong labels in 64','B wrong labels in 64']
for i,n in enumerate(names):print(f'{n}: mean {st[:,i].mean():.1f}  partitions 0-9 {st[:10,i].tolist()}  partition 10 {st[10,i]}')
