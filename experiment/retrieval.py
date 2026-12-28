"""No parameter updates. Vote among nine closest indexed labeled examples."""
import numpy as np,csv
from pathlib import Path
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
y=D[:,5]
def ids(s):return np.array(list(map(int,s.split(','))))
def bits(s,n):return np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))[:n]
def pack(s):return np.packbits(s).tobytes().hex()
dist=(D[:,None,1:5]!=D[None,:,1:5]).sum(axis=2)
with open('retrieval.csv','w',newline='') as out:
 w=csv.writer(out);w.writerow('seed monitor t mode gateA gateB'.split())
 for r in csv.DictReader(open('split.csv')):
  test,base,H=map(ids,[r['test'],r['trainGate'],r['history']])
  mask=bits(r['mask'],256);p=np.array([bits(r[k],1024) for k in 'AB'])
  for t in (0,32,64,128,256):
   h=H[:t];idx=np.r_[base,h]
   order=np.argsort(dist[np.ix_(test,idx)],axis=1,kind='stable')[:,:9]
   for mode in (['empty'] if not t else ['own','half','verified','mixed']):
    gates=[]
    for j in range(2):
     lab=p[j,h]
     if mode=='verified':lab=y[h]
     if mode=='half':lab=np.where(mask[:t],y[h],lab)
     if mode=='mixed':lab=np.where(mask[:t],p[0,h],p[1,h])
     gates.append(pack(np.r_[y[base],lab][order].sum(axis=1)>=5))
    w.writerow([r['seed'],'KNN',t,mode,*gates])
