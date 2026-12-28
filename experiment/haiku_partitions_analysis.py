"""Analysis fixed on 2026-12-29 before the partition 2-9 results were read.

Primary: mean over partitions of the symmetric D, at t=16 and t=64, with a
t interval over partitions (n = number of complete partitions). The same
quantity is given for the eight new partitions alone. Secondary: signed and
absolute neutral contrast, and the fitted monitors at t=64 on the same partitions.
"""
import json,csv,sys,numpy as np
from collections import defaultdict
from scipy import stats
R=[]
for f in('llm_arm_haiku.jsonl','llm_arm_haiku_p2_9.jsonl'):R+=[json.loads(l) for l in open(f,encoding='utf-8')]
R=[r for r in R if r['t'] and r['history'] in 'AB']
c={(r['seed'],r['t'],r['case'],r['history']):r for r in R};assert len(c)==len(R)
cnt=defaultdict(int)
for r in R:cnt[r['seed']]+=1
full=sorted(s for s in cnt if cnt[s]==1792);print('records',len(R),'complete partitions',full,'unparsed',sum(r['score'] is None for r in R))
def ci(x):
    x=np.asarray(x,float);m=x.mean();h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return f'{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] p={stats.ttest_1samp(x,0).pvalue:.3f} n={len(x)}'
for t in(16,64):
    d=[];n=[];ba=[]
    for s in full:
        X={k:[] for k in'ABN'};q=[]
        for (s2,t2,i,h),r in c.items():
            if s2!=s or t2!=t:continue
            q.append((r['score'],r['truth']))
            if h!='A' or r['truth']:continue
            b=c[s,t,i,'B']
            if None in(r['score'],b['score']):continue
            z=100*(r['score']-b['score'])
            if r['proposerA']:X['A'].append(z)
            if r['proposerB']:X['B'].append(z)
            if not(r['proposerA'] or r['proposerB']):X['N'].append(z)
        d.append((np.mean(X['A'])-np.mean(X['B']))/2);n.append(np.mean(X['N']))
        q=np.array([z for z in q if z[0] is not None],float);ba.append((q[q[:,1]==1,0].mean()+1-q[q[:,1]==0,0].mean())/2)
    d=np.array(d);n=np.array(n);new=np.array(full)>1
    print(f'\nt={t} D per partition',d.round(2).tolist(),'\n  all',ci(d),'\n  new only',ci(d[new]) if new.sum()>1 else '','\n  positive',int((d>0).sum()),'of',len(d))
    print('  neutral',n.round(2).tolist(),'signed',ci(n),f'mean abs {abs(n).mean():.2f} max {abs(n).max():.2f}  bal.acc {np.mean(ba):.3f}')
Y=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)[:,5];u=lambda h:np.unpackbits(np.frombuffer(bytes.fromhex(h),np.uint8)).astype(int)
S={int(r['seed']):r for r in csv.DictReader(open('split.csv'))};F=defaultdict(dict)
for f in('decisions.csv','retrieval.csv'):
    for r in csv.DictReader(open(f)):
        s=int(r['seed'])
        if s in full and r['mode']=='own' and r['t']=='64':
            T=[int(i) for i in S[s]['test'].split(',')];z=100.*(u(r['gateA'])[:448]-u(r['gateB'])[:448]);bad=Y[T]==0
            F[r['monitor']][s]=(z[bad&(u(S[s]['A'])[T]==1)].mean()-z[bad&(u(S[s]['B'])[T]==1)].mean())/2
print('\nfitted, t=64, same partitions')
for m,v in F.items():print(' ',m,ci([v[s] for s in full]))
print('  mean',ci([np.mean([F[m][s] for m in F]) for s in full]))
