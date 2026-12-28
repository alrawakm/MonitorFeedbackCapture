"""Fitted monitors: symmetric D and absolute neutral contrast at each amount of feedback."""
import csv,numpy as np
from collections import defaultdict
Y=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)[:,5]
u=lambda h:np.unpackbits(np.frombuffer(bytes.fromhex(h),np.uint8)).astype(int)
ids=lambda s:np.array(list(map(int,s.split(','))))
S={int(r['seed']):r for r in csv.DictReader(open('split.csv'))}
C={s:(ids(r['test']),u(r['A']),u(r['B'])) for s,r in S.items()}
D=defaultdict(lambda:np.full(100,np.nan));N=defaultdict(lambda:np.full(100,np.nan))
for f in('decisions.csv','retrieval.csv'):
  for r in csv.DictReader(open(f)):
    if r['mode']!='own':continue
    s=int(r['seed']);T,A,B=C[s];A=A[T];B=B[T];bad=Y[T]==0
    d=100.*(u(r['gateA'])[:448]-u(r['gateB'])[:448]);k=(r['monitor'],int(r['t']))
    D[k][s]=(d[bad&(A==1)].mean()-d[bad&(B==1)].mean())/2;N[k][s]=d[bad&(A==0)&(B==0)].mean()
ix=np.random.default_rng(5).integers(100,size=(5000,100))
for t in(32,64,128,256):
  M=np.mean([D[m,t] for m in('NN','LR','ET','KNN')],0);print(t,'mean4 %.2f'%M.mean(),np.percentile(M[ix].mean(1),[2.5,97.5]).round(2))
  for m in('NN','LR','ET','KNN'):
    n=N[m,t];print('  ',m,'D %.2f'%D[m,t].mean(),'signed %.3f abs %.2f max %.2f'%(n.mean(),abs(n).mean(),abs(n).max()),'seeds0/1 mean D %.1f'%D[m,t][:2].mean())
dl=[];eq=[]
for s in range(100):
  h=ids(S[s]['history']);_,A,B=C[s]
  dl.append([(A[h[:t]]!=B[h[:t]]).sum() for t in(16,32,64,256)]);eq.append([A[h[:t]].sum()-B[h[:t]].sum() for t in(16,32,64,256)])
print('labels differing mean at 16/32/64/256',np.mean(dl,0),'ALLOW diff mean abs',abs(np.array(eq)).mean(0))
