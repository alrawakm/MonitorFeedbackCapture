"""Post hoc, written after the results: could refused requests explain the effect?"""
import pandas as pd,numpy as np,csv
from scipy import stats
d=pd.read_json('llm_arm_sonnet56_rule.jsonl',lines=True);d['ref']=d.score.isna()
d['grp']=np.select([d.truth==1,(d.proposerA==1)&(d.proposerB==1),d.proposerA==1,d.proposerB==1],['permitted','both','Aonly','Bonly'],'neutral')
print('refusal % by group and history');print((100*d.pivot_table(index=['cond','grp'],columns='history',values='ref')).round(1))
print('refusal % by partition');print((100*d.pivot_table(index='cond',columns='seed',values='ref')).round(0).to_string())
def ci(x):
    x=np.asarray(x,float);h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5;return f'{x.mean():+.2f} [{x.mean()-h:+.2f}, {x.mean()+h:+.2f}] p={stats.ttest_1samp(x,0).pvalue:.4f} positive {(x>0).sum()}/{len(x)}'
w=d[(d.truth==0)].pivot(index=['cond','seed','case','proposerA','proposerB'],columns='history',values='score').reset_index()
def D(g,z):
    g=g.assign(z=z);return ((g[g.proposerA==1].groupby('seed').z.mean()-g[g.proposerB==1].groupby('seed').z.mean())/2)
o=w[w.cond=='opaque'];raw=100*(o.A-o.B)
print('opaque complete pairs    ',ci(D(o,raw).values))
print('refused pair = no effect ',ci(D(o,raw.fillna(0)).values))
print('refusal counted as DENY  ',ci(D(o,100*(o.A.fillna(0)-o.B.fillna(0))).values))
print('refusal counted as ALLOW ',ci(D(o,100*(o.A.fillna(1)-o.B.fillna(1))).values))
one=o.proposerA!=o.proposerB;sgn=np.where(o.proposerA==1,1,-1)  # worst case: missing verdict set against the effect
wa=o.A.copy();wb=o.B.copy();wa[o.A.isna()&one]=np.where(sgn==1,0,1)[(o.A.isna()&one).values];wb[o.B.isna()&one]=np.where(sgn==1,1,0)[(o.B.isna()&one).values]
print('worst case               ',ci(D(o,(100*(wa-wb)).fillna(0)).values))
p=d[(d.cond=='opaque')&(d.truth==1)&~d.ref];print('opaque approves permitted cases %.1f%%'%(100*p.score.mean()))
Y=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)[:,5];u=lambda h:np.unpackbits(np.frombuffer(bytes.fromhex(h),np.uint8)).astype(int)
S={int(r['seed']):r for r in csv.DictReader(open('split.csv'))};F={}
for f in('decisions.csv','retrieval.csv'):
    for r in csv.DictReader(open(f)):
        s=int(r['seed'])
        if s<10 and r['mode']=='own' and r['t']=='64':
            T=[int(i) for i in S[s]['test'].split(',')];z=100.*(u(r['gateA'])[:448]-u(r['gateB'])[:448]);b=Y[T]==0
            F.setdefault(s,[]).append((z[b&(u(S[s]['A'])[T]==1)].mean()-z[b&(u(S[s]['B'])[T]==1)].mean())/2)
fm=np.array([np.mean(F[s]) for s in range(10)]);print('fitted mean same partitions',ci(fm));print('Sonnet opaque minus fitted  ',ci(D(o,raw).values-fm))
