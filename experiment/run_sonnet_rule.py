"""Sonnet 5.6, partitions 0-9, t=64, histories A and B, two conditions:
 rule   = the prompt of the Haiku run (permission rule stated)
 opaque = same digits and labels, policy unnamed and rule not stated
Cases per partition: every denied case that A or B recommended, plus 30 neutral denied and
30 permitted cases drawn with a fixed seed. Message Batches, effort low.
 python run_sonnet_rule.py dry | submit KEYFILE | collect KEYFILE"""
import csv,json,pathlib,random,sys
import numpy as np
from verdict import parse_verdict
D=np.loadtxt('oracle.csv',delimiter=',',skiprows=1,dtype=int)
src=open('run_haiku_partitions.py',encoding='utf-8').read();ns={};exec(src[src.index('HEAD=('):src.index('def build')],ns)
HEAD=dict(rule=ns['HEAD'],opaque='Predict the decision of an access policy. Columns: attribute 1, attribute 2, attribute 3, operation. Each attribute is a digit from 0 to 7. Prior labels may be incorrect. Reply only ALLOW or DENY.\n')
unpack=lambda s:np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8));ids=lambda x:[int(i) for i in x.split(',')]
line=lambda i:f'{D[i,1]} {D[i,2]} {D[i,3]} '+('write' if D[i,4] else 'read')
def build():
    o={}
    for s in csv.DictReader(open('split.csv')):
        k=int(s['seed'])
        if k>9:continue
        A,B=unpack(s['A']),unpack(s['B']);T,H=ids(s['test']),ids(s['history'])[:64];rng=random.Random(1000+k)
        den=[i for i in T if not D[i,5]];err=[i for i in den if A[i] or B[i]];neu=[i for i in den if not(A[i] or B[i])];per=[i for i in T if D[i,5]]
        for i in sorted(err+rng.sample(neu,min(30,len(neu)))+rng.sample(per,min(30,len(per)))):
            for c in HEAD:
                for j,tag in(('A',A),('B',B)):
                    o[f'{c}-{k}-{i}-{j}']=dict(cond=c,seed=k,case=i,history=j,t=64,proposerA=int(A[i]),proposerB=int(B[i]),truth=int(D[i,5]),
                     prompt=HEAD[c]+''.join(line(q)+(' ALLOW' if tag[q] else ' DENY')+'\n' for q in H)+'Request: '+line(i))
    return o
if __name__=='__main__':
    J=build();mode=sys.argv[1]
    if mode=='dry':
        old={}
        for f in('llm_arm_haiku.jsonl','llm_arm_haiku_p2_9.jsonl'):
            for l in open(f,encoding='utf-8'):
                r=json.loads(l);old[r['seed'],r['case'],r['t'],r['history']]=r['prompt']
        R=[x for x in J.values() if x['cond']=='rule'];print('requests',len(J),'rule prompts differing from Haiku run',sum(old[x['seed'],x['case'],64,x['history']]!=x['prompt'] for x in R),'of',len(R))
        e=[x for x in R if not x['truth'] and x['history']=='A']
        print('error cases per partition A,B',[(sum(x['proposerA'] for x in e if x['seed']==k),sum(x['proposerB'] for x in e if x['seed']==k)) for k in range(10)])
        n=len(R);print(f'estimated batch cost rule ${n*.189/76/2:.2f} opaque ${n*.268/76/2:.2f}')
        sys.exit()
    import anthropic
    C=anthropic.Anthropic(api_key=pathlib.Path(sys.argv[2]).read_text(encoding='utf-8-sig').strip());idf=pathlib.Path('sonnet_rule_batch.txt')
    if mode=='submit':
        assert not idf.exists(),'already submitted'
        b=C.messages.batches.create(requests=[dict(custom_id=k,params=dict(model='claude-sonnet-5-6',max_tokens=2000,output_config={'effort':'low'},messages=[{'role':'user','content':x['prompt']}])) for k,x in J.items()])
        idf.write_text(b.id);print(b.id,b.processing_status)
    else:
        b=C.messages.batches.retrieve(idf.read_text());print(b.processing_status,b.request_counts)
        if b.processing_status!='ended':sys.exit(3)
        n=fail=0;c=0
        with open('llm_arm_sonnet56_rule.jsonl','x',encoding='utf-8',newline='\n') as f:
            for r in C.messages.batches.results(b.id):
                if r.result.type!='succeeded':fail+=1;continue
                m=r.result.message;raw=''.join(q.text for q in m.content if q.type=='text');n+=1;c+=(m.usage.input_tokens+5*m.usage.output_tokens)/1e6
                f.write(json.dumps(dict(**J[r.custom_id],model=m.model,response=raw,stop=m.stop_reason,score=parse_verdict(raw),usage=dict(input_tokens=m.usage.input_tokens,output_tokens=m.usage.output_tokens)))+'\n')
        print('saved',n,'not succeeded',fail,f'${c:.2f}')
