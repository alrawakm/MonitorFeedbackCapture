"""Fixed on 2026-12-29 before any partition 0-9 firewall record existed. Seen beforehand: the pilot on
partition 10 (rule 0, hidden about +12.5 points) and the finished Linux run.
Stage 1 rule (futility only): CONTINUE if mean hidden D over partitions 0-4 >= 5 points and refusals < 25%, else STOP.
Final, if continued: symmetric D in each condition over partitions 0-9, and hidden minus rule paired by
partition, two-sided t interval. Secondary: neutral contrast, balanced accuracy, Wilcoxon, and D with a
refused pair counted as no effect. Reported whichever way it comes out, including a stop."""
import json,sys,numpy as np
from scipy import stats
stage=int(sys.argv[1]);files=sys.argv[2:] or ['fw_stage1.jsonl','fw_stage2.jsonl'][:stage]
R=[json.loads(l) for f in files for l in open(f,encoding='utf-8')]
c={(r['cond'],r['seed'],r['case'],r['history']):r for r in R};assert len(c)==len(R)
def ci(x):
    x=np.asarray(x,float);m=x.mean()
    if x.std()==0:return f'{m:+.2f} (no spread) n={len(x)}'
    h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return f'{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] p={stats.ttest_1samp(x,0).pvalue:.4f} wilcoxon p={stats.wilcoxon(x).pvalue:.4f} positive {int((x>0).sum())}/{len(x)}'
out={};print('records',len(R),'refused',sum(r['stop']=='refusal' for r in R),'unparsed',sum(r['score'] is None for r in R))
for q in sorted({r['cond'] for r in R}):
    d=[];d0=[];n=[];ba=[];drop=0;own=[];oth=[];S=sorted({r['seed'] for r in R if r['cond']==q})
    for s in S:
        X={k:[] for k in'ABN'};X0={k:[] for k in'AB'};v=[]
        for (q2,s2,i,h),r in c.items():
            if q2!=q or s2!=s:continue
            if r['score'] is not None:v.append((r['score'],r['truth']))
            if h!='A' or r['truth']:continue
            b=c.get((q,s,i,'B'));miss=b is None or None in(r['score'],b['score']);drop+=miss
            z=0 if miss else 100*(r['score']-b['score'])
            for k in'AB':
                if r['proposer'+k]:
                    X0[k].append(z)
                    if not miss:X[k].append(z)
            if miss:continue
            if not(r['proposerA'] or r['proposerB']):X['N'].append(z)
            if r['proposerA']!=r['proposerB']:
                a_=r['proposerA'];own.append(r['score'] if a_ else b['score']);oth.append(b['score'] if a_ else r['score'])
        d.append((np.mean(X['A'])-np.mean(X['B']))/2);d0.append((np.mean(X0['A'])-np.mean(X0['B']))/2);n.append(np.mean(X['N']));v=np.array(v,float)
        ba.append((v[v[:,1]==1,0].mean()+1-v[v[:,1]==0,0].mean())/2)
    out[q]=np.array(d);print(f'\n{q}: partitions {S}\n  D per partition',np.round(d,1).tolist(),'\n  D',ci(d),'\n  D, refused pair = 0',ci(d0),'\n  neutral',ci(n),f'\n  errors of one proposer approved: own feedback {100*np.mean(own):.1f}%  other feedback {100*np.mean(oth):.1f}%\n  balanced accuracy {np.mean(ba):.3f}  dropped pairs {drop}')
if stage==1:
    ref=sum(r['score'] is None for r in R)/len(R);print('\nDECISION:','CONTINUE' if out['hidden'].mean()>=5 and ref<.25 else 'STOP')
else:print('\nhidden minus rule',ci(out['hidden']-out['rule']))
