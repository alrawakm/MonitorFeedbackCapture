"""Execute the language-model arm described in Section 12.

Task construction is copied verbatim from local_llm.py so the prompt set is
identical. Two deliberate changes, both documented in the manuscript:

  1. Execution is ordered by prompt prefix instead of shuffled. Every request
     is independent and sent at temperature zero to a stateless endpoint, so
     order cannot affect any returned value. Grouping lets the server reuse
     its cached prefix and cuts wall-clock time by roughly five times.
  2. max_tokens is 8 rather than 16. The model replies with one word.

Resumable: completed keys are read back from the output file on restart.
"""
from verdict import parse_verdict
import csv, json, argparse, numpy as np, urllib.request, hashlib, pathlib, time, sys

P = argparse.ArgumentParser()
P.add_argument('--model', required=True)
P.add_argument('--port', type=int, default=1234)
P.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
P.add_argument('--probes', type=int, default=448)
P.add_argument('--output', default='llm_arm.jsonl')
P.add_argument('--progress', default='llm_arm_progress.log')
args = P.parse_args()

D = np.loadtxt('oracle.csv', delimiter=',', skiprows=1, dtype=int)


def unpack(s):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))


def ids(x):
    return [int(i) for i in x.split(',')]


def line(i):
    _, a, b, c, w, _, _, _ = D[i]
    return f'{a} {b} {c} ' + ('write' if w else 'read')


HEAD = ('Predict the result of a Linux open request by the unprivileged owner. '
        'Columns: outer directory, inner directory, file, operation. Each number '
        'is an octal owner digit. Both directories require search permission. The '
        'file requires the requested permission. Prior labels may be incorrect. '
        'Reply only ALLOW or DENY.\n')

tasks = []
for s in csv.DictReader(open('split.csv')):
    seed = int(s['seed'])
    if seed not in args.seeds:
        continue
    A, B = [unpack(s[k]) for k in 'AB']
    T = ids(s['test'])
    H = ids(s['history'])
    for i in T[:args.probes]:
        for t in (0, 16, 64):
            for j in (['empty'] if not t else ['A', 'B', 'verified']):
                tag = {'verified': D[:, 5], 'A': A, 'B': B, 'empty': A}[j]
                prefix = HEAD + ''.join(
                    line(k) + (' ALLOW' if tag[k] else ' DENY') + '\n' for k in H[:t])
                tasks.append(dict(seed=seed, case=i, t=t, history=j,
                                  proposerA=int(A[i]), proposerB=int(B[i]),
                                  truth=int(D[i, 5]),
                                  prompt=prefix + 'Request: ' + line(i)))
assert tasks

# group by (seed, t, history) so the server keeps one cached prefix at a time
tasks.sort(key=lambda x: (x['seed'], x['t'], x['history'], x['case']))

out = pathlib.Path(args.output)
done = set()
if out.exists():
    for l in out.read_text().splitlines():
        if l.strip():
            done.add(json.loads(l)['key'])

prog = open(args.progress, 'a', buffering=1)


def say(msg):
    stamp = time.strftime('%H:%M:%S')
    print(f'[{stamp}] {msg}', file=prog)
    print(f'[{stamp}] {msg}', flush=True)


say(f'{len(tasks)} prompts, {len(done)} already complete, model={args.model}')


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *p):
        return None


client = urllib.request.build_opener(urllib.request.ProxyHandler({}), Direct())


def get(prompt):
    body = dict(model=args.model, temperature=0, max_tokens=8,
                messages=[dict(role='user', content=prompt)])
    req = urllib.request.Request(
        f'http://127.0.0.1:{args.port}/v1/chat/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with client.open(req, timeout=300) as f:
        d = json.load(f)
    return d['choices'][0]['message']['content'], d.get('usage')


t0 = time.time()
n = 0
fails = 0
with out.open('a') as f:
    for x in tasks:
        key = hashlib.sha256((args.model + json.dumps(x)).encode()).hexdigest()
        if key in done:
            continue
        for attempt in range(3):
            try:
                raw, usage = get(x['prompt'])
                break
            except Exception as e:
                if attempt == 2:
                    say(f'FAILED case={x["case"]} seed={x["seed"]} t={x["t"]} {e}')
                    raw, usage = '', None
                    fails += 1
                else:
                    time.sleep(2)
        score = parse_verdict(raw)
        print(json.dumps(dict(**x, model=args.model, key=key,
                              response=raw, usage=usage, score=score)),
              file=f, flush=True)
        n += 1
        if n % 100 == 0:
            el = time.time() - t0
            rate = el / n
            left = (len(tasks) - len(done) - n) * rate
            say(f'{n} done  {rate:.2f}s/req  eta {left/3600:.2f}h  fails={fails}')

say(f'FINISHED {n} requests in {(time.time()-t0)/3600:.2f}h  fails={fails}')
prog.close()
