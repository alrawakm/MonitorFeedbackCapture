"""Independent, vectorized check of crossed rates from the bit strings."""
import numpy as np,pandas as pd
def decode(col,n):return np.unpackbits(np.array([list(bytes.fromhex(x)) for x in col],dtype=np.uint8),axis=1)[:,:n].astype(int)
s=pd.read_csv('split.csv',dtype=str);assert len(s)==100
t=np.array([list(map(int,x.split(','))) for x in s.test])
for _,r in s.iterrows():
 assert sorted(sum([list(map(int,r[x].split(','))) for x in ['trainA','trainB','trainGate','history','test']],[]))==list(range(1024))
d=pd.read_csv('oracle.csv')
assert (d.expected==d.allowed).all() and d.allowed.sum()==128
ok=d.allowed.values[t];p=[np.take_along_axis(decode(s[j],1024),t,axis=1) for j in 'AB']
u,v=[a*(1-ok) for a in p]
assert u.sum(1).min()>0 and v.sum(1).min()>0
def calc(frame):
 i=frame.seed.values;l,r=[decode(frame[j],448) for j in ('gateA','gateB')]
 a,b=u[i],v[i]
 return (((a/a.sum(1)[:,None]-b/b.sum(1)[:,None])*(l-r)).sum(1)/2,((a*l+b*r).mean(1)/2),1-((l+r)*ok[i]).sum(1)/112)
m=pd.read_csv('metrics.csv')
for f,stats in [(pd.concat([pd.read_csv(x,dtype={'gateA':str,'gateB':str}) for x in ['decisions.csv','retrieval.csv']],ignore_index=True),m),(pd.read_csv('extra.csv',dtype={'gateA':str,'gateB':str}),None)]:
 for name,result in zip(['D','pass_bad','block'],calc(f)):
  assert np.allclose(result,(stats if stats is not None else f)[name].values)
 print('checked',len(f),'paired records')
x=m[m.t==256];rng=np.random.default_rng(78);idx=rng.integers(0,100,(5000,100))
a=[]
for k,g in x.groupby('monitor'):
 for y in ['pass_bad','block','D']:
  b=g.pivot(index='seed',columns='mode',values=y)
  for mode in ['half','verified','mixed']:
   v=(b['own']-b[mode]).values*100
   a.append([k,y,mode,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])])
c=pd.DataFrame(a,columns='monitor outcome comparator mean lo hi'.split());c.to_csv('differences.csv',index=False)
print(c[(c.comparator=='verified')&(c.outcome=='pass_bad')])
print('All checks passed')
