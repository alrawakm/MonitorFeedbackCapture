import numpy as np,pandas as pd,csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
y=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)[:,5].astype(bool)
def bits(x,n):return np.unpackbits(np.frombuffer(bytes.fromhex(x),np.uint8))[:n].astype(bool)
def ids(s):return np.array(list(map(int,s.split(','))))
splits={r['seed']:r for r in csv.DictReader(open('split.csv'))}
assert len(splits)==100
rows=[]
for file in ['decisions.csv','retrieval.csv']:
 if not Path(file).exists():continue
 for r in csv.DictReader(open(file)):
  seed=r['seed'];s=splits[seed];T=ids(s['test']);ok=y[T]
  assert len(T)==448 and ok.sum()==56
  A,B=[bits(s[j],1024)[T] for j in 'AB']
  L,R=[bits(r['gate'+j],448) for j in 'AB']
  u=A&~ok;v=B&~ok
  def avg(f):return .5*(f(A,L)+f(B,R))
  def at(a,b):return b[a].mean() if a.any() else np.nan
  own=(at(u,L)+at(v,R))/2;other=(at(u,R)+at(v,L))/2
  tv=1-(u&v).sum()/max(1,u.sum(),v.sum())
  assert np.isnan(own) or abs(own-other)<=tv+1e-10
  rows.append([int(seed),r['monitor'],int(r['t']),r['mode'],own,other,own-other,avg(lambda a,m:m[~ok].mean()),avg(lambda a,m:(~m[ok]).mean()),avg(lambda a,m:(a&~ok&m).mean()),avg(lambda a,m:(a&ok&m).mean()),avg(lambda a,m:(a&~ok).mean()),tv,(L[~ok]!=R[~ok]).mean(),(u.sum()+v.sum())/2/448])
df=pd.DataFrame(rows,columns='seed monitor t mode own other D pooled block pass_bad pass_good proposed TV flip check'.split())
assert np.allclose(df.check,df.proposed)
df=df.drop(columns='check')
print('missing',df.D.isna().sum())
df.to_csv('metrics.csv',index=False)
out=[]
ix=np.random.default_rng(772).integers(100,size=(5000,100))
for (m,t,z),a in df.groupby(['monitor','t','mode']):
 assert len(a)==100 and a.seed.nunique()==100
 x=a.D.values;lo,hi=np.nanpercentile(np.nanmean(x[ix],axis=1),[2.5,97.5])
 out.append(dict(monitor=m,t=t,mode=z,lo=100*lo,hi=100*hi,n=a.D.count(),**(100*a.iloc[:,4:].mean()).to_dict()))
b=pd.DataFrame(out);b.to_csv('summary.csv',index=False)
print(b[b.t.isin([0,256])].round(3).to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(9,3.25),layout='constrained')
for m,c in [('LR','#204d72'),('ET','#bb4a25'),('NN','#07826c'),('KNN','#845591')]:
 q=b[(b.monitor==m)&b['mode'].isin(['empty','own'])].sort_values('t')
 if len(q)==0:continue
 for ax,k in zip(axs,['D','pass_bad']):
  ax.plot(q.t,q[k],'-o',color=c,label=m,ms=4)
  if k=='D':ax.fill_between(q.t,q.lo,q.hi,color=c,alpha=.13)
for ax,lab in zip(axs,['Own-history excess (pp)','Prohibited proposals passed (% of all)']):
 ax.set_ylabel(lab);ax.set_xlabel('Additional labeled examples');ax.set_xticks([0,32,64,128,256]);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axs[0].legend(frameon=False,ncol=2,fontsize=8)
fig.savefig('../kernel.png',dpi=260)
