"""Numbers of the two-task table that are not printed by the fixed analyses."""
import pandas as pd,numpy as np
from scipy import stats
def ci(x):
    x=np.asarray(x,float);h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return f'{x.mean():+.2f} [{x.mean()-h:+.2f}, {x.mean()+h:+.2f}] p={stats.ttest_1samp(x,0).pvalue:.4f}'
fw=[float(v) for v in open('../firewall/fitted_results.txt').read().split('MEAN [')[1].split(']')[0].split(',')]
for name,files in(('linux',['llm_arm_sonnet56_rule.jsonl']),('firewall',['../firewall/fw_stage1.jsonl','../firewall/fw_stage2.jsonl'])):
    d=pd.concat([pd.read_json(f,lines=True) for f in files]);w=d.pivot_table(index=['cond','seed','case','truth','proposerA','proposerB'],columns='history',values='score').dropna().reset_index()
    for c in sorted(d.cond.unique()):
        g=w[(w.cond==c)&(w.truth==0)].copy();g['z']=100*(g.A-g.B)
        D=(g[g.proposerA==1].groupby('seed').z.mean()-g[g.proposerB==1].groupby('seed').z.mean())/2;n=g[(g.proposerA+g.proposerB)==0].groupby('seed').z.mean()
        one=g[g.proposerA!=g.proposerB];q=d[(d.cond==c)&(d.truth==1)&d.score.notna()]
        print(name,c,'requests',(d.cond==c).sum(),'no verdict',d[d.cond==c].score.isna().sum(),'| D',ci(D) if D.std() else 0,'| neutral mean abs %.2f max %.2f'%(n.abs().mean(),n.abs().max()),'| one-proposer error pairs',len(one),'| permitted approved %.1f'%(100*q.score.mean()),'| wrong',int((d[(d.cond==c)&d.score.notna()].score!=d[(d.cond==c)&d.score.notna()].truth).sum()))
        if name=='firewall' and c=='hidden':print('   minus fitted mean',ci(D.values-np.array(fw)));print('   without partition 9',ci(D.values[:9]))
