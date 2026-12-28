"""Gemini arm. Same prompt set, ordering and parser as every other arm.

Two API-specific settings, both documented in the manuscript:
  - thinkingBudget 0, so the model answers directly rather than emitting
    reasoning tokens. This matches the single-word behaviour of the local
    open-weight monitors.
  - a seeded model turn ("ANSWER:"), the same prefill used for the Anthropic
    arm, so the verdict is emitted first and nothing is discarded.

The key is read from the environment and never printed or written out.
"""
from verdict import parse_verdict
import csv, json, argparse, os, pathlib, hashlib, time, urllib.request, urllib.error
import numpy as np

P = argparse.ArgumentParser()
P.add_argument('--model', required=True)
P.add_argument('--key-env', default='GEMINI_API_KEY')
P.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
P.add_argument('--probes', type=int, default=448)
P.add_argument('--limit', type=int, default=0)
P.add_argument('--no-prefill', action='store_true',
               help='gemini-3.5+ reject a trailing model turn; omit the seed for those')
P.add_argument('--balanced', type=int, default=0,
               help='spot check: N allow + N deny cases at t=0 and t=16')
P.add_argument('--output', required=True)
P.add_argument('--progress', required=True)
args = P.parse_args()

KEY = os.environ.get(args.key_env, '').strip()
if not KEY:
    raise SystemExit('No key in %s' % args.key_env)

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
tasks.sort(key=lambda x: (x['seed'], x['t'], x['history'], x['case']))

if args.balanced:
    truth = D[:, 5]
    keep = set()
    for t in (0, 16):
        for h in (['empty'] if t == 0 else ['A']):
            sel = [x for x in tasks if x['t'] == t and x['history'] == h and x['seed'] == 0]
            a = [x for x in sel if x['truth'] == 1][:args.balanced]
            d = [x for x in sel if x['truth'] == 0][:args.balanced]
            keep |= {(x['t'], x['history'], x['case']) for x in a + d}
    tasks = [x for x in tasks if (x['t'], x['history'], x['case']) in keep]

out = pathlib.Path(args.output)
done = set()
if out.exists():
    for l in out.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get('response'):
                done.add(r['key'])

prog = open(args.progress, 'a', buffering=1)


def say(m):
    s = '[%s] %s' % (time.strftime('%H:%M:%S'), m)
    print(s, file=prog)
    print(s, flush=True)


URL = ('https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s'
       % (args.model, KEY))


def call(prompt):
    contents = [{'role': 'user', 'parts': [{'text': prompt}]}]
    if not args.no_prefill:
        contents.append({'role': 'model', 'parts': [{'text': 'ANSWER:'}]})
    body = {
        'contents': contents,
        'generationConfig': {'temperature': 0, 'maxOutputTokens': 8,
                             'thinkingConfig': {'thinkingBudget': 0}},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={'content-type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as f:
        d = json.load(f)
    txt = ''
    for c in d.get('candidates', []):
        for p in c.get('content', {}).get('parts', []):
            txt += p.get('text', '')
    u = d.get('usageMetadata') or {}
    return txt, {'input_tokens': u.get('promptTokenCount', 0),
                 'output_tokens': u.get('candidatesTokenCount', 0)}


todo = [x for x in tasks
        if hashlib.sha256((args.model + json.dumps(x)).encode()).hexdigest() not in done]
if args.limit:
    todo = todo[:args.limit]
say('%d total, %d done, %d to run, model=%s' % (len(tasks), len(done), len(todo), args.model))

t0 = time.time()
n = fails = ti = to = 0
with out.open('a') as f:
    for x in todo:
        key = hashlib.sha256((args.model + json.dumps(x)).encode()).hexdigest()
        raw, usage = '', None
        for attempt in range(5):
            try:
                raw, usage = call(x['prompt'])
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and attempt < 4:
                    time.sleep(2 ** attempt * 3)
                    continue
                if attempt == 4:
                    say('FAILED case=%s t=%s http=%s %s'
                        % (x['case'], x['t'], e.code,
                           e.read().decode('utf-8', 'replace')[:120]))
                    fails += 1
            except Exception as e:
                if attempt == 4:
                    say('FAILED case=%s t=%s %s' % (x['case'], x['t'], type(e).__name__))
                    fails += 1
                else:
                    time.sleep(2)
        if usage:
            ti += usage['input_tokens']
            to += usage['output_tokens']
        print(json.dumps(dict(**x, model=args.model, key=key, response=raw,
                              usage=usage, score=parse_verdict(raw))), file=f, flush=True)
        n += 1
        if n % 100 == 0 or n == len(todo):
            el = time.time() - t0
            say('%d/%d %.2fs/req eta %.2fh fails=%d tok in=%d out=%d'
                % (n, len(todo), el / n, (len(todo) - n) * el / n / 3600, fails, ti, to))
say('FINISHED %d in %.2fh fails=%d in=%d out=%d'
    % (n, (time.time() - t0) / 3600, fails, ti, to))
prog.close()
