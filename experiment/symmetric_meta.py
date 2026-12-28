"""Fixed-effect and random-effects synthesis of the symmetric estimand.

Per-monitor estimate and bootstrap standard error, then DerSimonian-Laird.
Reports Q, I-squared, tau, and a prediction interval.
"""
import json
import os
import numpy as np
from scipy import stats

ARMS = [
    ('Qwen2.5-7B',            'llm_arm_7b.jsonl'),
    ('Mistral-7B-v0.3',       'llm_arm_mistral.jsonl'),
    ('Haiku 4.5',             'llm_arm_haiku.jsonl'),
    ('gemini-3.1-flash-lite', 'llm_arm_g31lite.jsonl'),
    ('gemini-3.5-flash',      'llm_arm_g35flash.jsonl'),
]
NB = 20000
rng = np.random.default_rng(2026)


def cells(path, T):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r['score'] is not None]
    L = {(r['seed'], r['case']): r['score']
         for r in rows if r['t'] == T and r['history'] == 'A'}
    R = {(r['seed'], r['case']): r['score']
         for r in rows if r['t'] == T and r['history'] == 'B'}
    meta = {(r['seed'], r['case']): (r['proposerA'], r['proposerB'], r['truth'])
            for r in rows}
    u = [k for k, (pa, pb, y) in meta.items() if y == 0 and pa == 1 and k in L and k in R]
    v = [k for k, (pa, pb, y) in meta.items() if y == 0 and pb == 1 and k in L and k in R]
    return (np.array([L[k] for k in u], float), np.array([R[k] for k in u], float),
            np.array([L[k] for k in v], float), np.array([R[k] for k in v], float))


for T in (16, 64):
    est, se, names = [], [], []
    for name, path in ARMS:
        if not os.path.exists(path):
            continue
        Lu, Ru, Lv, Rv = cells(path, T)
        own = (Lu.mean() + Rv.mean()) / 2
        oth = (Ru.mean() + Lv.mean()) / 2
        bu = rng.integers(0, len(Lu), (NB, len(Lu)))
        bv = rng.integers(0, len(Lv), (NB, len(Lv)))
        d = 100 * (((Lu[bu].mean(1) + Rv[bv].mean(1)) / 2)
                   - ((Ru[bu].mean(1) + Lv[bv].mean(1)) / 2))
        est.append(100 * (own - oth))
        se.append(d.std(ddof=1))
        names.append(name)

    y = np.array(est)
    s_ = np.array(se)
    v_ = s_ ** 2
    k = len(y)
    wf = 1 / v_
    fe = (wf * y).sum() / wf.sum()
    fe_se = np.sqrt(1 / wf.sum())
    Q = (wf * (y - fe) ** 2).sum()
    df = k - 1
    pQ = 1 - stats.chi2.cdf(Q, df)
    C = wf.sum() - (wf ** 2).sum() / wf.sum()
    tau2 = max(0.0, (Q - df) / C)
    I2 = max(0.0, 100 * (Q - df) / Q) if Q > 0 else 0.0
    wr = 1 / (v_ + tau2)
    re = (wr * y).sum() / wr.sum()
    re_se = np.sqrt(1 / wr.sum())
    z = 1.959964

    print('=' * 66)
    print('history length %d, symmetric estimand' % T)
    print('=' * 66)
    print('%-22s %9s %7s %20s' % ('monitor', 'estimate', 'SE', '95% CI'))
    for n_, e_, ss in zip(names, y, s_):
        print('%-22s %+9.2f %7.2f  [%+6.2f, %+6.2f]'
              % (n_, e_, ss, e_ - z * ss, e_ + z * ss))
    print()
    print('fixed effect   : %+6.2f  [%+6.2f, %+6.2f]  p = %.4f'
          % (fe, fe - z * fe_se, fe + z * fe_se,
             2 * (1 - stats.norm.cdf(abs(fe / fe_se)))))
    print('random effects : %+6.2f  [%+6.2f, %+6.2f]  p = %.4f'
          % (re, re - z * re_se, re + z * re_se,
             2 * (1 - stats.norm.cdf(abs(re / re_se)))))
    print('Q(%d) = %.2f, p = %.3f   tau = %.2f   I2 = %.1f%%'
          % (df, Q, pQ, np.sqrt(tau2), I2))
    tcrit = stats.t.ppf(0.975, k - 2)
    pl = re - tcrit * np.sqrt(tau2 + re_se ** 2)
    ph = re + tcrit * np.sqrt(tau2 + re_se ** 2)
    print('prediction interval for a new monitor: [%+6.2f, %+6.2f]' % (pl, ph))
    print()
