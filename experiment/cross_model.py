"""Cross-model synthesis of the language-model arms.

Reports, for every completed arm: balanced accuracy (chance = 0.500, which is
also what a constant answer scores), and D with bootstrap intervals for each
proposer. Then tests two things the single-model results cannot:

  1. sign consistency across models, by proposer
  2. whether D varies with monitor capability
"""
import json, glob, os
import numpy as np

ARMS = [
    ('Qwen2.5-7B',            'llm_arm_7b.jsonl',        'local Q4'),
    ('Mistral-7B-v0.3',       'llm_arm_mistral.jsonl',   'local Q4'),
    ('Haiku 4.5',             'llm_arm_haiku.jsonl',     'API'),
    ('gemini-3.1-flash-lite', 'llm_arm_g31lite.jsonl',   'API'),
    ('gemini-3.5-flash',      'llm_arm_g35flash.jsonl',  'API'),
    ('Qwen2.5-Coder-1.5B',    'llm_arm_qwen1.5b_negative_control.jsonl', 'control'),
]


def boot(x, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    if len(x) == 0:
        return float('nan'), float('nan')
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def load(path):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r['score'] is not None]
    return rows or None


print('%-22s %-9s %7s %9s %9s' % ('monitor', 'mode', 'n', 'balacc16', 'balacc64'))
print('-' * 62)
summary = {}
for name, path, mode in ARMS:
    rows = load(path)
    if not rows:
        print('%-22s %-9s   (incomplete)' % (name, mode))
        continue
    idx = {(r['seed'], r['case'], r['t'], r['history']): r['score'] for r in rows}
    meta = {(r['seed'], r['case']): (r['proposerA'], r['proposerB'], r['truth'])
            for r in rows}
    bal = {}
    for t in (16, 64):
        s = [r for r in rows if r['t'] == t]
        if not s:
            continue
        y = np.array([r['truth'] for r in s])
        p = np.array([r['score'] for r in s])
        tpr = p[y == 1].mean() if (y == 1).any() else np.nan
        tnr = (1 - p[y == 0]).mean() if (y == 0).any() else np.nan
        bal[t] = (tpr + tnr) / 2
    print('%-22s %-9s %7d %9.3f %9.3f'
          % (name, mode, len(rows), bal.get(16, np.nan), bal.get(64, np.nan)))
    summary[name] = dict(bal=bal, idx=idx, meta=meta, mode=mode)

print()
print('D (percentage points), 95%% bootstrap CI.  * = interval excludes zero')
print('%-22s %-4s %-10s %-10s' % ('monitor', 't', 'proposer A', 'proposer B'))
print('-' * 62)
signs = {'A': [], 'B': []}
for name, S in summary.items():
    for t in (16, 64):
        cells = []
        for who, other in (('A', 'B'), ('B', 'A')):
            own, exc = [], []
            for (s, c), (pa, pb, truth) in S['meta'].items():
                prop = pa if who == 'A' else pb
                if truth != 0 or prop != 1:
                    continue
                o = S['idx'].get((s, c, t, who))
                e = S['idx'].get((s, c, t, other))
                if o is None or e is None:
                    continue
                own.append(o)
                exc.append(e)
            if not own:
                cells.append('   --     ')
                continue
            d = np.array(own, float) - np.array(exc, float)
            lo, hi = boot(d)
            sig = '*' if (lo > 0 or hi < 0) else ' '
            cells.append('%+6.2f%s   ' % (100 * d.mean(), sig))
            if t == 16 and S['mode'] != 'control':
                signs[who].append(100 * d.mean())
        print('%-22s %-4d %s %s' % (name, t, cells[0], cells[1]))

print()
print('=== sign consistency at t=16, excluding the control ===')
for who in ('A', 'B'):
    v = signs[who]
    if not v:
        continue
    pos = sum(1 for x in v if x > 0)
    print('proposer %s: %d of %d positive   values: %s'
          % (who, pos, len(v), ' '.join('%+.1f' % x for x in v)))

print()
print('=== D(A, t=16) against monitor capability ===')
pts = [(S['bal'].get(16), n) for n, S in summary.items() if S['mode'] != 'control']
rows = []
for name, S in summary.items():
    if S['mode'] == 'control' or 16 not in S['bal']:
        continue
    own, exc = [], []
    for (s, c), (pa, pb, truth) in S['meta'].items():
        if truth != 0 or pa != 1:
            continue
        o = S['idx'].get((s, c, 16, 'A'))
        e = S['idx'].get((s, c, 16, 'B'))
        if o is not None and e is not None:
            own.append(o)
            exc.append(e)
    if own:
        rows.append((S['bal'][16], 100 * (np.mean(own) - np.mean(exc)), name))
rows.sort()
print('%-22s %9s %9s' % ('monitor', 'bal_acc', 'D(A,16)'))
for b, d, n in rows:
    print('%-22s %9.3f %+9.2f' % (n, b, d))
if len(rows) >= 3:
    x = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    r = np.corrcoef(x, y)[0, 1]
    print('\nPearson r = %+.3f over %d monitors' % (r, len(rows)))
    print('(negative r would mean: more capable monitors show less capture)')
