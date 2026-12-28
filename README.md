# Monitor feedback capture

Replication package for *Captured by the agent it watches: feedback exposure
shifts a security monitor's approval of one proposer's errors*.

Two monitor replicas receive feedback histories of equal length from different
proposers, then replay identical requests. The quantity measured is the excess
approval a monitor gives to the errors of the proposer whose history it saw.

## Result

The excess approval of the fitted monitors grows with the amount of feedback. The
mean over four fitted monitors is 4.44 percentage points at 32 examples and 20.46
points at 256 examples (100 partitions).

Claude Haiku 4.5 receives the feedback in the prompt and shows 4.38 points at 64
examples over ten partitions, with a 95 per cent interval of 1.41 to 7.34 and
p = 0.009. The fitted monitors show 9.36 points on the same partitions. The result at
16 examples (3.43 points) is only suggestive.

The other four language models were tested on two partitions, and their results are
not conclusive. The pooled estimate over five models on these two partitions is 3.43
points at 16 examples and 2.16 points at 64 examples.

The feedback can also change the general permissiveness of a monitor. This change
reaches 15.81 points for Mistral-7B on cases that neither proposer recommended. The
symmetric comparison removes the common part of this change. The signed neutral
contrast of the fitted monitors averages to about zero over the partitions, so the
absolute value for each partition is also reported.

A monitor that always gives the same answer scores exactly zero on the measure.

## Ground truth

The oracle is the Linux kernel. A collector sets owner permission digits on a
temporary directory pair and file, attempts an open as the unprivileged owner,
and records the outcome and errno. 1,024 cases: every combination of outer
directory digit, inner directory digit, file digit and operation. 128 permitted,
896 denied. No production data, no human subjects. Linux enforced every
permission throughout; no model recommendation was executed.

## Layout

    manuscript/     LaTeX source, bibliography, figures, compiled PDF
    experiment/     collection, training, analysis, and all monitor records
    simulation/     the 200-seed controlled simulation and its outputs

## Language-model records

Every request and response is retained, 6,272 per monitor and 2,506 for the
control. The extension of Claude Haiku 4.5 has 14,336 more:

    experiment/llm_arm_7b.jsonl                       Qwen2.5-7B-Instruct
    experiment/llm_arm_mistral.jsonl                  Mistral-7B-Instruct-v0.3
    experiment/llm_arm_haiku.jsonl                    Claude Haiku 4.5
    experiment/llm_arm_haiku_p2_9.jsonl               Claude Haiku 4.5, partitions 2 to 9
    experiment/llm_arm_g31lite.jsonl                  gemini-3.1-flash-lite
    experiment/llm_arm_g35flash.jsonl                 gemini-3.5-flash
    experiment/llm_arm_qwen1.5b_negative_control.jsonl  degenerate control

Each line carries the seed, case, history length, history source, both proposer
recommendations, the kernel label, the full prompt, the raw reply, token usage
and the parsed verdict.

All decoding is greedy, so every reply is reproducible from its prompt. Verdicts
are extracted by one rule applied to every model, the first occurrence of ALLOW
or DENY (`experiment/verdict.py`). The rule was fixed before the arms were
compared and leaves the first completed arm bit-identical.

## Reproducing

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    bash run_all.sh

By default the scripts read the supplied `experiment/oracle.csv`. To repeat the
permission measurements, run as an ordinary unprivileged user on a local
filesystem:

    COLLECT=1 bash run_all.sh

The collector touches only its own temporary objects, expects a 128/896 split
and aborts on a mismatch.

### Analyses

    experiment/analyze.py          fitted monitors, the published estimand
    experiment/validate.py         independent reconstruction of key rates
    experiment/llm_symmetric.py    language models under the same estimand
    experiment/symmetric_meta.py   fixed and random effects synthesis
    experiment/confound_test.py    the permissiveness control
    experiment/dose_and_neutral.py            fitted monitors at each amount of feedback
    experiment/haiku_partitions_analysis.py   Claude Haiku 4.5 over ten partitions

`experiment/offline_adjusted.py` and `experiment/analyze_llm.py` compute a
one-sided variant that conditions on a single proposer. It is retained because
the contrast between the one-sided and symmetric readings is discussed in the
paper, but the symmetric form is the estimand.

## Monitor selection

Nine models were screened. A model had to return a verdict within a short token
budget, and its decisions had to change with the history source. Three were rejected:
one for throughput, one for the response format and one because it did not separate
the classes. One was kept as a negative control. The paper reports the full screening.

## Environment

Local models ran on CPU at 4-bit quantization, which constrains model scale and
excluded one candidate on throughput rather than capability. Quantized weights
are not the weights their developers released.

## Checksums

`SHA256SUMS` covers the supplied outputs. Verify before regenerating:

    sha256sum -c SHA256SUMS
