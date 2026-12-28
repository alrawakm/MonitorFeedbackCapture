"""Fixed splits. Scores for every held-out probe and every training condition."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import numpy as np, csv, sklearn, sys, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
data=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
X=np.column_stack([np.eye(8)[data[:,i]] for i in (1,2,3)]+[data[:,4]])
Y=data[:,5]
def fit(k,T,y,seed):
 if k=='LR':m=LogisticRegression(C=4,class_weight='balanced',max_iter=500)
 elif k=='ET':m=ExtraTreesClassifier(n_estimators=32,class_weight='balanced',random_state=seed,n_jobs=1)
 elif k=='NN':m=MLPClassifier(hidden_layer_sizes=(24,),activation='tanh',solver='lbfgs',alpha=1,tol=.0001,max_iter=3000,random_state=seed)
 with warnings.catch_warnings():
  warnings.simplefilter('error',ConvergenceWarning)
  if k=='NN':
   w=len(y)/(2*np.bincount(y)[y]);m.fit(X[T],y,sample_weight=w)
  else:m.fit(X[T],y)
 return m
def run(seed):
 rng=np.random.default_rng(seed)
 p,q=[rng.permutation(np.where(Y==i)[0]) for i in (0,1)]
 parts=[];n=0
 for size in (96,96,128,256,448):
  parts.append(rng.permutation(np.r_[p[7*n:7*(n+size//8)],q[n:n+size//8]]));n+=size//8
 a,b,base,H,T=parts
 assert len(np.unique(np.concatenate(parts)))==1024
 # Independent proposer training. Same candidate workload for both.
 pred=np.array([fit('LR',z,Y[z],seed).predict(X) for z in (a,b)])
 coin=rng.integers(2,size=len(H)).astype(bool)
 def pack(x):return np.packbits(x).tobytes().hex()
 record=[seed,*[','.join(map(str,z)) for z in parts],pack(pred[0]),pack(pred[1]),pack(coin)]
 rows=[]
 for k in ('LR','ET','NN'):
  for t in (0,32,64,128,256):
   h=H[:t];tr=np.r_[base,h]
   for mode in (['empty'] if not t else ['own','half','verified','mixed']):
    ps=[]
    for j in range(2):
     if j and mode in ['verified','mixed','empty']:ps.append(ps[0]);continue
     labels=pred[j,h].copy()
     if mode=='verified':labels=Y[h]
     if mode=='half':labels=np.where(coin[:t],Y[h],labels)
     if mode=='mixed':labels=np.where(coin[:t],pred[0,h],pred[1,h])
     m=fit(k,tr,np.r_[Y[base],labels],seed)
     ps.append(m.predict(X[T]))
    rows.append([seed,k,t,mode,*map(pack,ps)])
 return record,rows
if __name__=='__main__':
 print(sys.version,sklearn.__version__,np.__version__,flush=True)
 with open('split.csv','w',newline='') as s,open('decisions.csv','w',newline='') as d,ProcessPoolExecutor(5) as ex:
  w=csv.writer(s);v=csv.writer(d);w.writerow('seed trainA trainB trainGate history test A B mask'.split());v.writerow('seed monitor t mode gateA gateB'.split())
  for rec,rows in ex.map(run,range(100)):
   w.writerow(rec);v.writerows(rows)
   if rec[0]%10==0:print(rec[0],flush=True)
