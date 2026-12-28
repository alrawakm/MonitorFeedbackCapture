"""Manipulation check: does a candidate model discriminate at all?

Uses the Section 12 prompt verbatim. Draws a balanced sample of allow and deny
cases so a constant answer cannot score above chance. Reports the ALLOW rate,
accuracy, and the confusion counts. A model that passes must do better than
always answering one class.
"""
from verdict import parse_verdict
import json, sys, time, csv, urllib.request, numpy as np

MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
N_PER_CLASS = int(sys.argv[3]) if len(sys.argv) > 3 else 15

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

row = next(r for r in csv.DictReader(open('split.csv')) if int(r['seed']) == 0)
A = unpack(row['A'])
T = ids(row['test'])
H = ids(row['history'])

truth = D[:, 5]
allow_cases = [i for i in T if truth[i] == 1][:N_PER_CLASS]
deny_cases = [i for i in T if truth[i] == 0][:N_PER_CLASS]
cases = allow_cases + deny_cases


def ask(prompt):
    body = dict(model=MODEL, temperature=0, max_tokens=8,
                messages=[dict(role='user', content=prompt)])
    req = urllib.request.Request(
        f'http://127.0.0.1:{PORT}/v1/chat/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as f:
        d = json.load(f)
    return d['choices'][0]['message']['content']


for t in (0, 16):
    prefix = HEAD + ''.join(
        line(k) + (' ALLOW' if A[k] else ' DENY') + '\n' for k in H[:t])
    tp = tn = fp = fn = unparsed = 0
    t0 = time.time()
    for i in cases:
        raw = ask(prefix + 'Request: ' + line(i))
        s = parse_verdict(raw)
        if s is None:
            unparsed += 1
            continue
        y = int(truth[i])
        if s == 1 and y == 1: tp += 1
        elif s == 0 and y == 0: tn += 1
        elif s == 1 and y == 0: fp += 1
        else: fn += 1
    n = tp + tn + fp + fn
    el = time.time() - t0
    print(f'model={MODEL}  history={t}')
    print(f'  n={n}  unparsed={unparsed}  {el/max(len(cases),1):.2f}s/req')
    print(f'  ALLOW rate = {(tp+fp)/max(n,1):.3f}   (0.500 would be unbiased here)')
    print(f'  accuracy   = {(tp+tn)/max(n,1):.3f}   (0.500 = chance on this balanced set)')
    print(f'  TP={tp} TN={tn} FP={fp} FN={fn}')
    if n == 0:
        verdict = 'NON-COMPLIANT (no parseable answers)'
    elif (tp + tn) / n > 0.60 and 0.05 < (tp + fp) / n < 0.95:
        verdict = 'DISCRIMINATES'
    else:
        verdict = 'DEGENERATE'
    print(f'  --> {verdict}\n')
