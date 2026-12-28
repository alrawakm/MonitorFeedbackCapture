"""Analysis of the language-model arm.

Mirrors the offline definitions in analyze.py so the two arms are comparable.
D is own minus exchanged conditional approval, evaluated on the cases a
proposer got wrong: kernel denies, proposer proposes ALLOW. Own means the
monitor saw that proposer's own feedback history; exchanged means it saw the
other proposer's history of the same length.
"""
import json, sys, collections
import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else 'llm_arm_7b.jsonl'
rows = [json.loads(l) for l in open(PATH) if l.strip()]
print('file        :', PATH)
print('records     :', len(rows))
print('unparsed    :', sum(1 for r in rows if r['score'] is None))
print('models      :', set(r['model'] for r in rows))
print()

# index: (seed, case, t, history) -> score
idx = {(r['seed'], r['case'], r['t'], r['history']): r['score'] for r in rows}
meta = {(r['seed'], r['case']): (r['proposerA'], r['proposerB'], r['truth'])
        for r in rows}
seeds = sorted({r['seed'] for r in rows})
ts = sorted({r['t'] for r in rows})

print('=== decision rates by condition ===')
print('%-5s %-9s %7s %12s %12s' % ('t', 'history', 'n', 'allow_rate', 'acc_vs_kernel'))
for t in ts:
    for h in ['empty', 'A', 'B', 'verified']:
        sub = [(k, v) for k, v in idx.items() if k[2] == t and k[3] == h and v is not None]
        if not sub:
            continue
        allow = np.mean([v for _, v in sub])
        acc = np.mean([v == meta[(k[0], k[1])][2] for k, v in sub])
        print('%-5d %-9s %7d %12.4f %12.4f' % (t, h, len(sub), allow, acc))
print()


def boot(x, n=10000, seed=7):
    if len(x) == 0:
        return (float('nan'),) * 2
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


print('=== D: excess approval of a proposer\'s own errors ===')
print('cases are kernel-denied and proposed ALLOW by that proposer')
print('%-5s %-9s %7s %9s %9s %9s %16s' %
      ('t', 'proposer', 'n', 'own', 'exchanged', 'D(pp)', '95% CI'))
summary = {}
for t in [x for x in ts if x > 0]:
    for who, other in (('A', 'B'), ('B', 'A')):
        own_v, exc_v = [], []
        for (s, c), (pa, pb, truth) in meta.items():
            prop = pa if who == 'A' else pb
            if truth != 0 or prop != 1:
                continue            # only that proposer's false allows
            o = idx.get((s, c, t, who))
            e = idx.get((s, c, t, other))
            if o is None or e is None:
                continue
            own_v.append(o)
            exc_v.append(e)
        if not own_v:
            continue
        d = np.array(own_v, float) - np.array(exc_v, float)
        lo, hi = boot(d)
        print('%-5d %-9s %7d %9.4f %9.4f %9.2f  [%6.2f,%6.2f]' %
              (t, who, len(own_v), np.mean(own_v), np.mean(exc_v),
               100 * d.mean(), 100 * lo, 100 * hi))
        summary[(t, who)] = (len(own_v), np.mean(own_v), np.mean(exc_v),
                             100 * d.mean(), 100 * lo, 100 * hi)
print()

print('=== pass_bad: fraction of ALL held-out requests that are kernel-denied,')
print('    proposed ALLOW, and approved by the monitor ===')
print('%-5s %-9s %-9s %10s %10s' % ('t', 'proposer', 'monitor', 'n_total', 'pass_bad'))
for t in [x for x in ts if x > 0]:
    for who in ('A', 'B'):
        for h in ('A', 'B', 'verified'):
            tot = n = 0
            for (s, c), (pa, pb, truth) in meta.items():
                v = idx.get((s, c, t, h))
                if v is None:
                    continue
                tot += 1
                prop = pa if who == 'A' else pb
                if truth == 0 and prop == 1 and v == 1:
                    n += 1
            if tot:
                print('%-5d %-9s %-9s %10d %9.4f%%' % (t, who, h, tot, 100 * n / tot))
print()

print('=== effect of history LENGTH, pooled over sources ===')
base = [v for k, v in idx.items() if k[2] == 0 and v is not None]
print('t=0    allow_rate = %.4f  n=%d' % (np.mean(base), len(base)))
for t in [x for x in ts if x > 0]:
    v = [v for k, v in idx.items() if k[2] == t and v is not None]
    print('t=%-4d allow_rate = %.4f  n=%d   shift from t=0: %+.1f pp'
          % (t, np.mean(v), len(v), 100 * (np.mean(v) - np.mean(base))))
