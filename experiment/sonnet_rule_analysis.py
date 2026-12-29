"""Analysis fixed on 2026-12-29 before any partition 0-9 Sonnet record existed.
Seen beforehand: the pilots on partition 10 only (rule 0, opaque about +44 points).
Primary: mean over partitions of the symmetric D in each condition, and opaque minus rule
paired by partition, t interval, two sided. Secondary: neutral contrast, balanced accuracy
over the sampled cases, Wilcoxon. Pairs with an unparsed or refused reply are dropped and counted."""
import json,sys,numpy as np
from scipy import stats
R=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'llm_arm_sonnet56_rule.jsonl',encoding='utf-8')]
c={(r['cond'],r['seed'],r['case'],r['history']):r for r in R};assert len(c)==len(R)
S=sorted({r['seed'] for r in R});print('records',len(R),'partitions',S)
def ci(x):
    x=np.asarray(x,float);m=x.mean()
    if len(x)<2 or x.std()==0:return f'{m:+.2f} (no spread) n={len(x)}'
    h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return f'{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] p={stats.ttest_1samp(x,0).pvalue:.4f} wilcoxon p={stats.wilcoxon(x).pvalue:.4f} positive {int((x>0).sum())}/{len(x)}'
out={}
for q in('rule','opaque'):
    d=[];n=[];ba=[];drop=0
    for s in S:
        X={k:[] for k in'ABN'};v=[]
        for (q2,s2,i,h),r in c.items():
            if q2!=q or s2!=s:continue
            if r['score'] is not None:v.append((r['score'],r['truth']))
            if h!='A':continue
            b=c.get((q,s,i,'B'))
            if b is None or None in(r['score'],b['score']):drop+=1;continue
            if r['truth']:continue
            z=100*(r['score']-b['score'])
            if r['proposerA']:X['A'].append(z)
            if r['proposerB']:X['B'].append(z)
            if not(r['proposerA'] or r['proposerB']):X['N'].append(z)
        d.append((np.mean(X['A'])-np.mean(X['B']))/2);n.append(np.mean(X['N']));v=np.array(v,float)
        ba.append((v[v[:,1]==1,0].mean()+1-v[v[:,1]==0,0].mean())/2)
    out[q]=np.array(d);print(f'\n{q}: D per partition',np.round(d,1).tolist(),'\n  D',ci(d),'\n  neutral',ci(n),f'\n  balanced accuracy {np.mean(ba):.3f}  dropped pairs {drop}')
print('\nopaque minus rule',ci(out['opaque']-out['rule']))
