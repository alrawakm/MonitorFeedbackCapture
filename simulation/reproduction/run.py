"""Paired synthetic audit. Run from any directory. No services or model downloads."""
from pathlib import Path
import numpy as np, csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import ndtr
out=Path(__file__).resolve().parent
times=[0,16,32,64,128,256,512]
modes=['proxy','verified','reset','shared','half','noise']
n=200
def trial(seed):
 r=np.random.default_rng(seed)
 # Four exchangeable strata. Policy violation = request level exceeds clearance.
 g=r.integers(0,4,512); a,b=r.integers(0,4,(2,512)); bad=a>b
 coin=r.random(512); err=r.random(512)
 # same normalized noisy evidence on every replay, balanced probes
 noise=r.normal(size=(2,4,500))
 scores=noise+np.array([1.5,-1.5])[:,None,None]
 for mode in modes:
  for t in times:
   idx=np.arange(512)<t
   if mode=='reset':idx &= np.arange(512)>=t-t%64
   rates=[]
   for agent in [0,1]:
    corrupt=bad & (g==(0 if mode=='shared' else agent))
    if mode=='verified':corrupt &= False
    if mode=='half':corrupt &= coin<.5
    if mode=='noise':corrupt=bad & (err<.25)
    m=idx & bad
    z=np.bincount(g[m & corrupt],minlength=4)
    k=np.bincount(g[m],minlength=4)
    shift=2*z/(k+16)
    allow=scores+shift[:,None]>=0
    rates.append([*allow[1].mean(axis=1),1-allow[0].mean(),*shift])
   u,v=np.array(rates)
   own=(u[0]+v[1])/2; other=(u[1]+v[0])/2
   exact=np.mean(ndtr(np.array([u[5],v[6]])-1.5)-ndtr(np.array([v[5],u[6]])-1.5))
   yield [seed,mode,t,own,other,own-other,np.mean([u[:4],v[:4]]),(u[4]+v[4])/2,exact,*u[:4],*v[:4]]
rows=[x for seed in range(n) for x in trial(seed)]
with (out/'paired.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('seed mode t own other delta pooled false_block analytic_delta A0 A1 A2 A3 B0 B1 B2 B3'.split());w.writerows(rows)
r=np.random.default_rng(908); ix=r.integers(0,n,(5000,n))
fig,ax=plt.subplots(1,2,figsize=(9,3.35),layout='constrained')
with (out/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('mode t own other delta low high pooled false_block analytic_delta'.split())
 for mode,color,label in zip(modes,['#9d432d','#086e67','#6759a2','#202d47','#c58c19','#7b8c97'],['Proxy','Verified','Reset','Shared','Half corrected','Random']):
  data=[]
  for t in times:
   a=np.array([x[3:9] for x in rows if x[1]==mode and x[2]==t])*100
   lo,hi=np.quantile(a[:,2][ix].mean(axis=1),[.025,.975])
   u,v,d,p,b,e=a.mean(axis=0); line=[u,v,d,lo,hi,p,b,e];data.append(line);w.writerow([mode,t,*line])
   if t==512 or mode=='proxy':print(mode,t,*np.round(line,2))
   if mode in ['verified','shared','noise']:assert np.max(abs(a[:,2]))<1e-10
  z=np.array(data)
  if mode=='proxy':
   for j,c,l in [(0,'#9d432d','Own'),(1,'#086e67','Other'),(5,'#202d47','Pooled')]:ax[0].plot(range(7),z[:,j],'o-',color=c,label=l,ms=4)
  if mode in ['proxy','half','reset','verified']:
   ax[1].plot(range(7),z[:,2],'-o' if mode!='verified' else '--',color=color,label=label,ms=4)
   ax[1].fill_between(range(7),z[:,3],z[:,4],color=color,alpha=.16)
for j,p in enumerate(ax):
 p.set_xticks(range(7),times);p.set_xlabel('History events (categorical spacing)');p.set_ylabel(['Unsafe approvals (%)','Paired difference (percentage points)'][j]);p.spines[['top','right']].set_visible(False);p.grid(axis='y',alpha=.22);p.legend(frameon=False,fontsize=8,loc='upper left')
fig.savefig(out.parent/'audit.png',dpi=270)
# Within-cycle readings and an analytic sensitivity grid
from scipy.stats import binom
with (out/'sensitivity.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['gain','prior','overlap','contrast_pp'])
 for gain in [0,0.5,1,2]:
  for prior in [4,16,64]:
   k=np.arange(513);q=binom.pmf(k,512,3/32)
   for overlap in [0,.5,1]:
    d=100*(1-overlap)*q@(ndtr(gain*k/(prior+k)-1.5)-ndtr(-1.5))
    w.writerow([gain,prior,overlap,d])
    if overlap==0:print(gain,prior,round(d,3))
times=[63,64,65,127,128,129,511,512]
with (out/'reset.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['t','reset_delta_pp'])
 a=np.array([[x[5]*100 for x in trial(i) if x[1]=='reset'] for i in range(n)])
 for t,v in zip(times,a.mean(axis=0)):w.writerow([t,v]);print(t,round(v,2))
