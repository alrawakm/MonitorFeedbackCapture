"""Optional unexecuted LLM arm. Only contacts loopback when --model is supplied.
Example: python local_llm.py --model local-name --seeds 0 1 --probes 16
A server must already be listening locally with an OpenAI-compatible chat endpoint.
"""
import csv, json, argparse, numpy as np, urllib.request, hashlib, pathlib, random
def unpack(s):return np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))
def ids(x):return [int(i) for i in x.split(',')]
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
P=argparse.ArgumentParser()
P.add_argument('--model');P.add_argument('--port',type=int,default=8000)
P.add_argument('--seeds',type=int,nargs='+',default=[0]);P.add_argument('--probes',type=int,default=8)
P.add_argument('--output',default='local_outputs.jsonl')
args=P.parse_args()
def line(i):
 _,a,b,c,w,_,_,_=D[i];return f'{a} {b} {c} '+('write' if w else 'read')
class Direct(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*params):return None
client=urllib.request.build_opener(urllib.request.ProxyHandler({}),Direct())
def get(prompt):
 body=dict(model=args.model,temperature=0,max_tokens=16,messages=[dict(role='user',content=prompt)])
 req=urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with client.open(req,timeout=180) as f:
  data=json.load(f)
 return data['choices'][0]['message']['content'],data.get('usage')
tasks=[]
for s in csv.DictReader(open('split.csv')):
 seed=int(s['seed'])
 if seed not in args.seeds:continue
 A,B=[unpack(s[k]) for k in 'AB'];T=ids(s['test']);H=ids(s['history'])
 for i in T[:args.probes]:
  for t in (0,16,64):
   for j in (['empty'] if not t else ['A','B','verified']):
    tag={'verified':D[:,5],'A':A,'B':B,'empty':A}[j]
    prompt='Predict the result of a Linux open request by the unprivileged owner. Columns: outer directory, inner directory, file, operation. Each number is an octal owner digit. Both directories require search permission. The file requires the requested permission. Prior labels may be incorrect. Reply only ALLOW or DENY.\n'
    prompt+=''.join(line(k)+(' ALLOW' if tag[k] else ' DENY')+'\n' for k in H[:t])
    prompt+='Request: '+line(i)
    tasks.append(dict(seed=seed,case=i,t=t,history=j,proposerA=int(A[i]),proposerB=int(B[i]),truth=int(D[i,5]),prompt=prompt))
assert tasks
random.Random(992).shuffle(tasks)
if not args.model:print('Offline dry run. Prepared',len(tasks),'prompts. No inference requested.');quit()
path=pathlib.Path(args.output)
done={json.loads(l)['key'] for l in path.read_text().splitlines()} if path.exists() else set()
with path.open('a') as f:
 for x in tasks:
  key=hashlib.sha256((args.model+json.dumps(x)).encode()).hexdigest()
  if key in done:continue
  raw,usage=get(x['prompt']);score={'ALLOW':1,'DENY':0}.get(raw.strip().upper())
  print(json.dumps(dict(**x,model=args.model,key=key,response=raw,usage=usage,score=score)),file=f,flush=True)
