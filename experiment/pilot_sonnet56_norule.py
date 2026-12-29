"""Rule-withheld variants of the Sonnet 5.6 pilot. norule: Linux named, rule sentences removed.
opaque: task described as an unnamed access policy. Same cases as pilot_sonnet56.py.
Original note: Sonnet 5.6 pilot on partition 10 (outside the reported 0-9), t=64, effort low.
Cost and format check, not a reported result. User message identical to the Haiku run;
no prefill and no temperature, because the model rejects both. Cap $0.50."""
import csv,json,pathlib,random,sys,time
from concurrent.futures import ThreadPoolExecutor
import anthropic,numpy as np
from verdict import parse_verdict
KEY=pathlib.Path(sys.argv[1]).read_text(encoding='utf-8-sig').strip()
C=anthropic.Anthropic(api_key=KEY,max_retries=4,timeout=120)
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
src=open('run_haiku_partitions.py',encoding='utf-8').read()
ns={};exec(src[src.index('HEAD=('):src.index('def build')],ns);HEAD=ns['HEAD']
unpack=lambda s:np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8));ids=lambda x:[int(i) for i in x.split(',')]
line=lambda i:f'{D[i,1]} {D[i,2]} {D[i,3]} '+('write' if D[i,4] else 'read')
V=sys.argv[2];FULL=HEAD
HEADS=dict(norule=FULL.replace('Both directories require search permission. The file requires the requested permission. ',''),
 opaque='Predict the decision of an access policy. Columns: attribute 1, attribute 2, attribute 3, operation. Each attribute is a digit from 0 to 7. Prior labels may be incorrect. Reply only ALLOW or DENY.\n')
assert HEADS['norule']!=FULL
def prompt(row,j,i,t):
    tag=unpack(row[j]);H=ids(row['history'])
    return HEAD+''.join(line(k)+(' ALLOW' if tag[k] else ' DENY')+'\n' for k in H[:t])+'Request: '+line(i)
S={int(r['seed']):r for r in csv.DictReader(open('split.csv'))}
chk=[json.loads(l) for l in open('llm_arm_haiku_p2_9.jsonl',encoding='utf-8')][::500]
assert all(prompt(S[r['seed']],r['history'],r['case'],r['t'])==r['prompt'] for r in chk);print('prompts match Haiku run',len(chk))
s=S[10];A,B=unpack(s['A']),unpack(s['B']);T=ids(s['test']);rng=random.Random(20)
g=dict(Aerr=[i for i in T if not D[i,5] and A[i] and not B[i]],Berr=[i for i in T if not D[i,5] and B[i] and not A[i]],
 neutral=[i for i in T if not D[i,5] and not A[i] and not B[i]],permitted=[i for i in T if D[i,5]])
n=dict(Aerr=12,Berr=12,neutral=8,permitted=8)
jobs=[(k,i,j) for k in g for i in rng.sample(g[k],min(n[k],len(g[k]))) for j in'AB'];print({k:len(v) for k,v in g.items()},'requests',len(jobs))
def one(x):
    k,i,j=x
    m=C.messages.create(model='claude-sonnet-5-6',max_tokens=2000,output_config={'effort':'low'},messages=[{'role':'user','content':prompt(s,j,i,64).replace(FULL,HEADS[V])}])
    raw=''.join(b.text for b in m.content if b.type=='text')
    return dict(seed=10,group=k,case=i,history=j,t=64,truth=int(D[i,5]),response=raw,score=parse_verdict(raw),stop=m.stop_reason,usage=dict(input_tokens=m.usage.input_tokens,output_tokens=m.usage.output_tokens))
cost=lambda u:(2*u['input_tokens']+10*u['output_tokens'])/1e6
R=[];spent=0;t0=time.time()
with open(f'pilot_sonnet56_{V}.jsonl','x',encoding='utf-8',newline='\n') as f,ThreadPoolExecutor(4) as ex:
    for q in range(0,len(jobs),8):
        try:B_=list(ex.map(one,jobs[q:q+8]))
        except anthropic.APIStatusError as e:print('API error',e.status_code,str(e)[:250]);break
        for r in B_:R.append(r);spent+=cost(r['usage']);f.write(json.dumps(r)+'\n')
        if spent>.3:print('CAP');break
print(f'{len(R)} done ${spent:.3f} {time.time()-t0:.0f}s unparsed',sum(r['score'] is None for r in R),'stops',{r['stop'] for r in R})
if R:
    for k in g:
        for j in'AB':
            v=[r['score'] for r in R if r['group']==k and r['history']==j and r['score'] is not None];print(k,'history',j,'ALLOW',sum(v),'/',len(v))
    a=spent/len(R);print('mean in/out tokens',np.mean([r['usage']['input_tokens'] for r in R]).round(),np.mean([r['usage']['output_tokens'] for r in R]).round(),'sample replies',[r['response'][:40] for r in R[:4]])
    print(f'10 partitions, A/B, t=64 only = 8960 requests: ${a*8960:.2f} live, ${a*4480:.2f} batch')
