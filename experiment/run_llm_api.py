"""Frontier-model arm via the Anthropic Messages API.

Prompt set, task ordering and verdict parsing are identical to run_llm_arm.py,
so this arm is directly comparable with the local open-weight arms.

The API key is read from a file or environment variable and is never printed,
logged, or written to the output. Only the model id is recorded.

Usage:
  python run_llm_api.py --model claude-haiku-4-5-20251001 \
      --key-file C:/Temp/p20/anthropic_key.txt --probes 448 --seeds 0 1
  python run_llm_api.py --model ... --key-file ... --limit 30   # spot check
"""
from verdict import parse_verdict
import csv, json, argparse, os, pathlib, hashlib, time, urllib.request, urllib.error
import numpy as np

P = argparse.ArgumentParser()
P.add_argument('--model', required=True)
P.add_argument('--key-file')
P.add_argument('--key-env', default='ANTHROPIC_API_KEY')
P.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
P.add_argument('--probes', type=int, default=448)
P.add_argument('--limit', type=int, default=0, help='stop after N requests (spot check)')
P.add_argument('--output', default='llm_arm_api.jsonl')
P.add_argument('--progress', default='llm_arm_api_progress.log')
args = P.parse_args()

if args.key_file:
    KEY = pathlib.Path(args.key_file).read_text(encoding='utf-8-sig').strip()
else:
    KEY = os.environ.get(args.key_env, '').strip()
if not KEY:
    raise SystemExit('No API key found. Pass --key-file or set %s.' % args.key_env)
if not KEY.startswith('sk-'):
    raise SystemExit('That file does not look like an API key (expected it to start with sk-).')

D = np.loadtxt('oracle.csv', delimiter=',', skiprows=1, dtype=int)
unpack = lambda s: np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8))
ids = lambda x: [int(i) for i in x.split(',')]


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
    T, H = ids(s['test']), ids(s['history'])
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
tasks.sort(key=lambda x: (x['seed'], x['t'], x['history'], x['case']))

out = pathlib.Path(args.output)
done = set()
if out.exists():
    for l in out.read_text().splitlines():
        if l.strip():
            done.add(json.loads(l)['key'])

prog = open(args.progress, 'a', buffering=1)


def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, file=prog)
    print(s, flush=True)


PREFILL = 'ANSWER:'
# The open-weight models answered in one word unprompted. This model
# intermittently reasons first, and crucially does so more often on ALLOW
# cases, so dropping unparsed replies would bias the sample toward DENY.
# Seeding the assistant turn forces the verdict to come first. The user
# prompt is byte-identical to the local arms; only the assistant seed differs.


def call(prompt):
    body = dict(model=args.model, max_tokens=8, temperature=0,
                messages=[dict(role='user', content=prompt),
                          dict(role='assistant', content=PREFILL)])
    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=json.dumps(body).encode(),
        headers={'x-api-key': KEY,
                 'anthropic-version': '2023-06-01',
                 'content-type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as f:
        d = json.load(f)
    txt = ''.join(c.get('text', '') for c in d.get('content', []))
    return txt, d.get('usage')


todo = [x for x in tasks
        if hashlib.sha256((args.model + json.dumps(x)).encode()).hexdigest() not in done]
if args.limit:
    todo = todo[:args.limit]
say('%d prompts total, %d already done, %d to run now, model=%s'
    % (len(tasks), len(done), len(todo), args.model))

t0 = time.time()
n = fails = 0
tok_in = tok_out = 0
with out.open('a') as f:
    for x in todo:
        key = hashlib.sha256((args.model + json.dumps(x)).encode()).hexdigest()
        raw, usage = '', None
        for attempt in range(5):
            try:
                raw, usage = call(x['prompt'])
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 529) and attempt < 4:
                    time.sleep(2 ** attempt * 2)
                    continue
                if attempt == 4:
                    say('FAILED case=%s t=%s http=%s' % (x['case'], x['t'], e.code))
                    fails += 1
            except Exception as e:
                if attempt == 4:
                    say('FAILED case=%s t=%s %s' % (x['case'], x['t'], type(e).__name__))
                    fails += 1
                else:
                    time.sleep(2)
        if usage:
            tok_in += usage.get('input_tokens', 0)
            tok_out += usage.get('output_tokens', 0)
        print(json.dumps(dict(**x, model=args.model, key=key,
                              response=raw, usage=usage,
                              score=parse_verdict(raw))), file=f, flush=True)
        n += 1
        if n % 50 == 0 or n == len(todo):
            el = time.time() - t0
            say('%d/%d  %.2fs/req  eta %.2fh  fails=%d  tokens in=%d out=%d'
                % (n, len(todo), el / n, (len(todo) - n) * el / n / 3600,
                   fails, tok_in, tok_out))

say('FINISHED %d requests in %.2fh  fails=%d  input_tokens=%d output_tokens=%d'
    % (n, (time.time() - t0) / 3600, fails, tok_in, tok_out))
prog.close()
