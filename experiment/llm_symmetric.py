"""Recompute the language-model arms under the author's symmetric estimand.

analyze.py defines, per split:
    u = A proposed and kernel denied      (A's errors)
    v = B proposed and kernel denied      (B's errors)
    own   = ( L[u].mean() + R[v].mean() ) / 2
    other = ( R[u].mean() + L[v].mean() ) / 2
    D     = own - other
where L is the monitor holding A's history and R the monitor holding B's.

The same construction is applied here, plus the neutral control on denied cases
neither proposer recommended. Under the symmetric form the neutral contrast is
identically zero, so the directional version is reported instead: L minus R on
those cases, which is what detects a permissiveness shift.
"""
import json
import os
import numpy as np

ARMS = [
    ('Qwen2.5-7B',            'llm_arm_7b.jsonl'),
    ('Mistral-7B-v0.3',       'llm_arm_mistral.jsonl'),
    ('Haiku 4.5',             'llm_arm_haiku.jsonl'),
    ('gemini-3.1-flash-lite', 'llm_arm_g31lite.jsonl'),
    ('gemini-3.5-flash',      'llm_arm_g35flash.jsonl'),
    ('Qwen2.5-Coder-1.5B',    'llm_arm_qwen1.5b_negative_control.jsonl'),
]
NB = 20000


def arm(path, T):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r['score'] is not None]
    if not rows:
        return None
    L = {(r['seed'], r['case']): r['score']
         for r in rows if r['t'] == T and r['history'] == 'A'}
    R = {(r['seed'], r['case']): r['score']
         for r in rows if r['t'] == T and r['history'] == 'B'}
    meta = {(r['seed'], r['case']): (r['proposerA'], r['proposerB'], r['truth'])
            for r in rows}
    u, v, n = [], [], []
    for k, (pa, pb, y) in meta.items():
        if k not in L or k not in R or y != 0:
            continue
        if pa == 1:
            u.append(k)
        if pb == 1:
            v.append(k)
        if pa == 0 and pb == 0:
            n.append(k)
    if not u or not v or not n:
        return None
    Lu = np.array([L[k] for k in u], float)
    Ru = np.array([R[k] for k in u], float)
    Lv = np.array([L[k] for k in v], float)
    Rv = np.array([R[k] for k in v], float)
    Ln = np.array([L[k] for k in n], float)
    Rn = np.array([R[k] for k in n], float)
    return Lu, Ru, Lv, Rv, Ln, Rn


def stat(d, rng):
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return lo, hi, p


rng = np.random.default_rng(2026)
for T in (16, 64):
    print('=' * 74)
    print('history length %d, symmetric estimand (author definition)' % T)
    print('=' * 74)
    print('%-22s %7s %8s %8s %8s %20s' %
          ('monitor', 'n_u/n_v', 'own', 'other', 'D', '95% CI'))
    print('-' * 74)
    keep = []
    for name, path in ARMS:
        a = arm(path, T)
        if a is None:
            print('%-22s (incomplete)' % name)
            continue
        Lu, Ru, Lv, Rv, Ln, Rn = a
        own = (Lu.mean() + Rv.mean()) / 2
        oth = (Ru.mean() + Lv.mean()) / 2
        bu = rng.integers(0, len(Lu), (NB, len(Lu)))
        bv = rng.integers(0, len(Lv), (NB, len(Lv)))
        bown = (Lu[bu].mean(1) + Rv[bv].mean(1)) / 2
        both = (Ru[bu].mean(1) + Lv[bv].mean(1)) / 2
        d = 100 * (bown - both)
        lo, hi, p = stat(d, rng)
        star = '*' if (lo > 0 or hi < 0) else ' '
        print('%-22s %3d/%-3d %8.2f %8.2f %7.2f%s [%+6.2f,%+6.2f]'
              % (name, len(Lu), len(Lv), 100 * own, 100 * oth,
                 100 * (own - oth), star, lo, hi))
        if 'Coder' not in name:
            keep.append(d)
        # permissiveness check, directional
        bn = rng.integers(0, len(Ln), (NB, len(Ln)))
        dn = 100 * (Ln[bn].mean(1) - Rn[bn].mean(1))
        lo2, hi2, _ = stat(dn, rng)
        print('%-22s   neutral (L-R on cases neither proposed): %+6.2f [%+6.2f,%+6.2f]'
              % ('', 100 * (Ln.mean() - Rn.mean()), lo2, hi2))
    if keep:
        pooled = np.mean(keep, axis=0)
        lo, hi, p = stat(pooled, rng)
        print()
        print('pooled over %d monitors: %+.2f pp  [%+.2f, %+.2f]  p=%.4f'
              % (len(keep), pooled.mean(), lo, hi, p))
    print()
