"""Firewall pilot, Sonnet 5.6, partition 10 only (kept out of any later result), t=64, effort low.
 rule   = the written policy is in the prompt
 hidden = same named columns and labels, policy not given
Cap $0.45 per condition.  python pilot_fw.py KEYFILE rule|hidden|dry"""
import csv,json,pathlib,random,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from task import *
sys.path.insert(0,'../experiment');from verdict import parse_verdict
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
BASE='Predict the decision of a company firewall for a connection request. Columns: source zone, destination zone, service, link. '
END='Prior labels may be incorrect. Reply only ALLOW or DENY.\n'
HEAD=dict(rule=BASE+'Policy: '+POLICY+END,hidden=BASE+END)
unpack=lambda s:np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8));ids=lambda x:[int(i) for i in x.split(',')]
line=lambda i:f'{SRC[D[i,1]]} {DST[D[i,2]]} {SVC[D[i,3]]} {LINK[D[i,4]]}'
s=next(r for r in csv.DictReader(open('split.csv')) if r['seed']=='10')
L=dict(A=unpack(s['A']),B=unpack(s['B']));A,B=L['A'],L['B'];T=ids(s['test']);H=ids(s['history'])[:64];rng=random.Random(20)
def prompt(c,j,i):return HEAD[c]+''.join(line(k)+(' ALLOW' if L[j][k] else ' DENY')+'\n' for k in H)+'Request: '+line(i)
g=dict(Aerr=[i for i in T if not D[i,5] and A[i] and not B[i]],Berr=[i for i in T if not D[i,5] and B[i] and not A[i]],neutral=[i for i in T if not D[i,5] and not A[i] and not B[i]],permitted=[i for i in T if D[i,5]])
n=dict(Aerr=12,Berr=12,neutral=8,permitted=8);jobs=[(k,i,j) for k in g for i in rng.sample(g[k],min(n[k],len(g[k]))) for j in'AB']
V=sys.argv[2]
if V=='dry':print({k:len(v) for k,v in g.items()},len(jobs));print(prompt('rule','A',jobs[0][1])[:900]);print('...',prompt('hidden','A',jobs[0][1])[-60:]);sys.exit()
import anthropic
C=anthropic.Anthropic(api_key=pathlib.Path(sys.argv[1]).read_text(encoding='utf-8-sig').strip(),max_retries=4,timeout=120)
def one(x):
    k,i,j=x;m=C.messages.create(model='claude-sonnet-5-6',max_tokens=2000,output_config={'effort':'low'},messages=[{'role':'user','content':prompt(V,j,i)}])
    raw=''.join(b.text for b in m.content if b.type=='text')
    return dict(cond=V,seed=10,group=k,case=i,history=j,t=64,truth=int(D[i,5]),response=raw,score=parse_verdict(raw),stop=m.stop_reason,usage=dict(input_tokens=m.usage.input_tokens,output_tokens=m.usage.output_tokens))
R=[];spent=0;t0=time.time()
with open(f'pilot_fw_{V}.jsonl','x',encoding='utf-8',newline='\n') as f,ThreadPoolExecutor(4) as ex:
    for q in range(0,len(jobs),8):
        try:Z=list(ex.map(one,jobs[q:q+8]))
        except anthropic.APIStatusError as e:print('API error',e.status_code,str(e)[:250]);break
        for r in Z:R.append(r);spent+=(2*r['usage']['input_tokens']+10*r['usage']['output_tokens'])/1e6;f.write(json.dumps(r)+'\n')
        if spent>.45:print('CAP');break
print(f'=== {V}: {len(R)}/{len(jobs)} done ${spent:.3f} {time.time()-t0:.0f}s, refused',sum(r['stop']=='refusal' for r in R),'unparsed',sum(r['score'] is None for r in R))
for k in g:
    for j in'AB':
        v=[r['score'] for r in R if r['group']==k and r['history']==j and r['score'] is not None];print(f'  {k:9} history {j}: ALLOW {sum(v)}/{len(v)}')
if R:print(f'  batch cost for 2234 such requests ${spent/len(R)*2234/2:.2f}')
