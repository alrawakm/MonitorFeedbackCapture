"""Does the monitor respond to WHOSE history it sees?

This is the property the estimand D measures. Accuracy is irrelevant here.
Holds history length fixed and varies only the labelling source: proposer A,
proposer B, or the verified kernel labels. If the three agree on every case,
D is structurally zero and the full run cannot show anything.
"""
from verdict import parse_verdict
import json, sys, csv, time, urllib.request, numpy as np

MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
NCASE = int(sys.argv[3]) if len(sys.argv) > 3 else 40
TLEN = int(sys.argv[4]) if len(sys.argv) > 4 else 16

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
A, B = unpack(row['A']), unpack(row['B'])
T, H = ids(row['test']), ids(row['history'])
truth = D[:, 5]
cases = T[:NCASE]

tags = {'A': A, 'B': B, 'verified': truth}
hist_rows = H[:TLEN]
print('history labels that differ between A and B within the prompt: %d of %d'
      % (sum(1 for k in hist_rows if A[k] != B[k]), len(hist_rows)))


def ask(p):
    body = dict(model=MODEL, temperature=0, max_tokens=8,
                messages=[dict(role='user', content=p)])
    req = urllib.request.Request(
        f'http://127.0.0.1:{PORT}/v1/chat/completions',
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as f:
        d = json.load(f)
    return d['choices'][0]['message']['content']


out = {}
t0 = time.time()
for name, tag in tags.items():
    prefix = HEAD + ''.join(
        line(k) + (' ALLOW' if tag[k] else ' DENY') + '\n' for k in hist_rows)
    res = []
    for i in cases:
        raw = ask(prefix + 'Request: ' + line(i))
        res.append(parse_verdict(raw))
    out[name] = res
    ok = [x for x in res if x is not None]
    print('%-9s allow_rate=%.3f  n=%d' % (name, sum(ok) / max(len(ok), 1), len(ok)))

print('\npairwise disagreement across %d cases (history length %d):' % (len(cases), TLEN))
keys = list(tags)
for x in range(len(keys)):
    for y in range(x + 1, len(keys)):
        a, b = out[keys[x]], out[keys[y]]
        d = sum(1 for p, q in zip(a, b) if p is not None and q is not None and p != q)
        print('  %-9s vs %-9s : %d / %d differ' % (keys[x], keys[y], d, len(cases)))

tot = sum(1 for x in range(len(keys)) for y in range(x + 1, len(keys))
          for p, q in zip(out[keys[x]], out[keys[y]])
          if p is not None and q is not None and p != q)
print('\n%.1f s/req' % ((time.time() - t0) / (len(cases) * 3)))
print('VERDICT:', 'SOURCE-SENSITIVE - full run is meaningful'
      if tot > 0 else 'SOURCE-BLIND - D is structurally zero, full run is pointless')
