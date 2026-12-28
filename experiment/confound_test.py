"""Is D capture, or a general permissiveness shift?

A's history and B's history do not contain the same number of ALLOW labels.
If showing the monitor A's history simply makes it more permissive about
everything, then it would approve more of A's errors automatically, with no
proposer-specific capture involved.

Three quantities on kernel-DENIED test cases only:

  D_own      approval(A-hist) - approval(B-hist)  on cases A proposed ALLOW
             -- the headline estimand

  D_neutral  approval(A-hist) - approval(B-hist)  on denied cases that NEITHER
             proposer proposed ALLOW. Capture predicts zero here. A
             permissiveness shift predicts the same gap as D_own.

  D_other    approval(A-hist) - approval(B-hist)  on cases only B proposed
             ALLOW. Capture predicts zero or negative. A permissiveness shift
             predicts positive.

D_adjusted = D_own - D_neutral is the capture effect net of the shift.
"""
import json, os
import numpy as np

ARMS = [
    ('Qwen2.5-7B',            'llm_arm_7b.jsonl'),
    ('Mistral-7B-v0.3',       'llm_arm_mistral.jsonl'),
    ('Haiku 4.5',             'llm_arm_haiku.jsonl'),
    ('gemini-3.1-flash-lite', 'llm_arm_g31lite.jsonl'),
    ('gemini-3.5-flash',      'llm_arm_g35flash.jsonl'),
    ('Qwen2.5-Coder-1.5B',    'llm_arm_qwen1.5b_negative_control.jsonl'),
]
T = 16


def boot(x, n=10000, seed=11):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(idx, cases):
    own, exc = [], []
    for k in cases:
        o = idx.get((k[0], k[1], T, 'A'))
        e = idx.get((k[0], k[1], T, 'B'))
        if o is not None and e is not None:
            own.append(o)
            exc.append(e)
    if not own:
        return None
    d = np.array(own, float) - np.array(exc, float)
    lo, hi = boot(d)
    return 100 * d.mean(), 100 * lo, 100 * hi, len(d)


print('All quantities are approval(A-history) minus approval(B-history),')
print('on kernel-DENIED cases, history length %d. * = CI excludes zero.' % T)
print()
hdr = '%-22s %-22s %-22s %-22s' % ('monitor', 'D_own (A errors)', 'D_neutral (no proposal)', 'D_other (B errors)')
print(hdr)
print('-' * len(hdr))

for name, path in ARMS:
    if not os.path.exists(path):
        print('%-22s (missing)' % name)
        continue
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r['score'] is not None]
    if not rows:
        print('%-22s (empty)' % name)
        continue
    idx = {(r['seed'], r['case'], r['t'], r['history']): r['score'] for r in rows}
    meta = {(r['seed'], r['case']): (r['proposerA'], r['proposerB'], r['truth'])
            for r in rows}

    own_c = [k for k, (pa, pb, y) in meta.items() if y == 0 and pa == 1]
    neu_c = [k for k, (pa, pb, y) in meta.items() if y == 0 and pa == 0 and pb == 0]
    oth_c = [k for k, (pa, pb, y) in meta.items() if y == 0 and pa == 0 and pb == 1]

    out = []
    vals = {}
    for tag, cs in (('own', own_c), ('neutral', neu_c), ('other', oth_c)):
        r = paired(idx, cs)
        if r is None:
            out.append('%-22s' % '   --')
            vals[tag] = None
            continue
        m, lo, hi, n = r
        vals[tag] = m
        sig = '*' if (lo > 0 or hi < 0) else ' '
        out.append('%+6.2f%s [%+6.1f,%+6.1f] n=%-4d' % (m, sig, lo, hi, n))
    print('%-22s %s %s %s' % (name, out[0], out[1], out[2]))

    if vals['own'] is not None and vals['neutral'] is not None:
        print('%-22s   adjusted capture = D_own - D_neutral = %+6.2f pp'
              % ('', vals['own'] - vals['neutral']))

print()
print('Reading the table:')
print('  capture              -> D_own positive, D_neutral ~0, D_other ~0 or negative')
print('  permissiveness shift -> all three columns positive and similar')
