"""Haiku 4.5 on additional partitions, A and B histories only.

Prompts, prefill, temperature, max_tokens and verdict rule are those of
run_llm_api.py. Differences: four concurrent requests, a spending cap, and a
failed request is never written as an answer. Partitions run in order, so an
early stop leaves complete partitions. --replay N re-sends N stored prompts.
"""
import argparse,csv,hashlib,json,pathlib,random,sys,threading,time,urllib.error,urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from verdict import parse_verdict
P=argparse.ArgumentParser()
P.add_argument('--key-file',required=True);P.add_argument('--seeds',type=int,nargs='+',default=list(range(2,10)))
P.add_argument('--cap',type=float,default=9.0);P.add_argument('--replay',type=int,default=0)
P.add_argument('--output',default='llm_arm_haiku_p2_9.jsonl');a=P.parse_args()
KEY=pathlib.Path(a.key_file).read_text(encoding='utf-8-sig').strip()
MODEL='claude-haiku-4-5-20251001'
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
unpack=lambda s:np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))
ids=lambda x:[int(i) for i in x.split(',')]
line=lambda i:f'{D[i,1]} {D[i,2]} {D[i,3]} '+('write' if D[i,4] else 'read')
HEAD=('Predict the result of a Linux open request by the unprivileged owner. '
 'Columns: outer directory, inner directory, file, operation. Each number '
 'is an octal owner digit. Both directories require search permission. The '
 'file requires the requested permission. Prior labels may be incorrect. '
 'Reply only ALLOW or DENY.\n')
def build(seeds,hist):
    o=[]
    for s in csv.DictReader(open('split.csv')):
        if int(s['seed']) not in seeds:continue
        A,B=unpack(s['A']),unpack(s['B']);T,H=ids(s['test']),ids(s['history'])
        for i in T:
            for t in(16,64):
                for j in hist:
                    tag={'A':A,'B':B}[j]
                    p=HEAD+''.join(line(k)+(' ALLOW' if tag[k] else ' DENY')+'\n' for k in H[:t])+'Request: '+line(i)
                    o.append(dict(seed=int(s['seed']),case=i,t=t,history=j,proposerA=int(A[i]),proposerB=int(B[i]),truth=int(D[i,5]),prompt=p))
    return sorted(o,key=lambda x:(x['seed'],x['t'],x['history'],x['case']))
class Fatal(Exception):pass
stop=threading.Event()
def call(prompt):
    body=dict(model=MODEL,max_tokens=8,temperature=0,messages=[dict(role='user',content=prompt),dict(role='assistant',content='ANSWER:')])
    for k in range(7):
        if stop.is_set():raise Fatal('stopped')
        try:
            q=urllib.request.Request('https://api.anthropic.com/v1/messages',data=json.dumps(body).encode(),headers={'x-api-key':KEY,'anthropic-version':'2023-06-01','content-type':'application/json'})
            with urllib.request.urlopen(q,timeout=120) as f:d=json.load(f)
            return ''.join(c.get('text','') for c in d['content']),d['usage']
        except urllib.error.HTTPError as e:
            msg=e.read().decode(errors='replace')[:300]
            if e.code not in(429,500,502,503,504,529):print(f'HTTP {e.code}: {msg}',flush=True);stop.set();raise Fatal(f'HTTP {e.code}')
        except (urllib.error.URLError,TimeoutError,ConnectionError):pass
        time.sleep(min(60,2**k*2)+random.random())
    raise RuntimeError('retries exhausted')
cost=lambda u:(u['input_tokens']+5*u['output_tokens'])/1e6   # $1 in, $5 out per million
old=[json.loads(l) for l in open('llm_arm_haiku.jsonl',encoding='utf-8')]
if a.replay:
    mine={(x['seed'],x['case'],x['t'],x['history']):x['prompt'] for x in build([0,1],'AB')}
    ab=[r for r in old if r['t'] and r['history'] in 'AB']
    bad=sum(mine[r['seed'],r['case'],r['t'],r['history']]!=r['prompt'] for r in ab);print('prompt mismatches vs stored',bad,'of',len(ab))
    if bad:sys.exit(1)
    S=random.Random(1).sample(ab,a.replay);same=c=0
    with ThreadPoolExecutor(4) as ex:
        for r,(raw,u) in zip(S,ex.map(lambda r:call(r['prompt']),S)):
            same+=parse_verdict(raw)==r['score'];c+=cost(u)
    print(f'same verdict {same}/{len(S)}  cost ${c:.3f}');sys.exit()
out=pathlib.Path(a.output);done={};spent=0.
if out.exists():
    for l in open(out,encoding='utf-8'):
        r=json.loads(l);done[r['key']]=1;spent+=cost(r['usage'])
h=lambda x:hashlib.sha256((MODEL+json.dumps(x)).encode()).hexdigest()
todo=[x for x in build(a.seeds,'AB') if h(x) not in done]
print(len(todo),'to run, spent so far $%.2f'%spent,flush=True)
t0=time.time();n=fail=0
with open(out,'a',encoding='utf-8',newline='\n') as f,ThreadPoolExecutor(4) as ex:
    for i in range(0,len(todo),40):
        B=todo[i:i+40]
        def one(x):
            try:return x,call(x['prompt'])
            except Exception as e:return x,e
        for x,r in ex.map(one,B):
            if isinstance(r,Exception):fail+=1;err=r;continue
            raw,u=r;spent+=cost(u);n+=1
            f.write(json.dumps(dict(**x,model=MODEL,key=h(x),response=raw,usage=u,score=parse_verdict(raw)))+'\n')
        f.flush()
        if (i//40)%20==0:print(time.strftime('%H:%M:%S'),f'{n}/{len(todo)} fail={fail} ${spent:.2f} seed={B[-1]["seed"]} {time.time()-t0:.0f}s',flush=True)
        if stop.is_set():print('STOPPED',err);sys.exit(2)
        if spent>=a.cap:print('SPENDING CAP REACHED');sys.exit(3)
print(f'FINISHED {n} fail={fail} ${spent:.2f} {time.time()-t0:.0f}s')
sys.exit(1 if fail else 0)
