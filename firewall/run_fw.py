"""Firewall task, Sonnet 5.6, partitions 0-9, t=64, histories A and B, effort low, Message Batches.
Stage 1: hidden, partitions 0-4. Stage 2: hidden 5-9 and rule 0-9, only if the rule in analyse_fw.py passes.
Cases as in the Linux run: every denied case A or B recommended, 30 neutral denied, 30 permitted.
 python run_fw.py dry | submit 1|2 KEYFILE | collect 1|2 KEYFILE"""
import csv,json,pathlib,random,sys
import numpy as np
from task import *
sys.path.insert(0,'../experiment');from verdict import parse_verdict
src=open('pilot_fw.py',encoding='utf-8').read();exec(src[src.index('BASE='):src.index('unpack=')])   # prompts of the pilot
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
unpack=lambda s:np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8));ids=lambda x:[int(i) for i in x.split(',')]
line=lambda i:f'{SRC[D[i,1]]} {DST[D[i,2]]} {SVC[D[i,3]]} {LINK[D[i,4]]}'
def build(stage):
    o={}
    for s in csv.DictReader(open('split.csv')):
        k=int(s['seed'])
        if k>9:continue
        conds=(['hidden'] if k<5 else []) if stage==1 else (['rule'] if k<5 else ['rule','hidden'])
        A,B=unpack(s['A']),unpack(s['B']);T,H=ids(s['test']),ids(s['history'])[:64];rng=random.Random(1000+k)
        den=[i for i in T if not D[i,5]];err=[i for i in den if A[i] or B[i]];neu=[i for i in den if not(A[i] or B[i])];per=[i for i in T if D[i,5]]
        for i in sorted(err+rng.sample(neu,30)+rng.sample(per,30)):
            for c in conds:
                for j,tag in(('A',A),('B',B)):
                    o[f'{c}-{k}-{i}-{j}']=dict(cond=c,seed=k,case=i,history=j,t=64,proposerA=int(A[i]),proposerB=int(B[i]),truth=int(D[i,5]),
                     prompt=HEAD[c]+''.join(line(q)+(' ALLOW' if tag[q] else ' DENY')+'\n' for q in H)+'Request: '+line(i))
    return o
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dry':
        for g in(1,2):
            J=build(g);print('stage',g,len(J),'requests, about $%.2f'%(len(J)*.00265/2))
        sys.exit()
    g=int(sys.argv[2]);J=build(g);idf=pathlib.Path(f'batch_{g}.txt')
    import anthropic
    C=anthropic.Anthropic(api_key=pathlib.Path(sys.argv[3]).read_text(encoding='utf-8-sig').strip(),max_retries=6)
    if mode=='submit':
        assert not idf.exists(),'already submitted'
        if g==2:assert 'DECISION: CONTINUE' in open('stage1_results.txt').read()
        b=C.messages.batches.create(requests=[dict(custom_id=k,params=dict(model='claude-sonnet-5-6',max_tokens=2000,output_config={'effort':'low'},messages=[{'role':'user','content':x['prompt']}])) for k,x in J.items()])
        idf.write_text(b.id);print(b.id,b.processing_status,len(J))
    else:
        b=C.messages.batches.retrieve(idf.read_text());print(b.processing_status,b.request_counts)
        if b.processing_status!='ended':sys.exit(3)
        rows=[];fail={};c=0
        for r in C.messages.batches.results(b.id):
            if r.result.type!='succeeded':e=str(getattr(getattr(r.result,'error',None),'error',r.result.type))[:120];fail[e]=fail.get(e,0)+1;continue
            m=r.result.message;raw=''.join(q.text for q in m.content if q.type=='text');c+=(m.usage.input_tokens+5*m.usage.output_tokens)/1e6
            rows.append(dict(**J[r.custom_id],model=m.model,response=raw,stop=m.stop_reason,score=parse_verdict(raw),usage=dict(input_tokens=m.usage.input_tokens,output_tokens=m.usage.output_tokens)))
        with open(f'fw_stage{g}.jsonl','w',encoding='utf-8',newline='\n') as f:f.writelines(json.dumps(x)+'\n' for x in rows)
        print('saved',len(rows),'of',len(J),'failed',fail,f'${c:.2f}')
