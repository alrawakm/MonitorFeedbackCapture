# Monitor feedback capture

Replication package for *Captured by the agent it watches: feedback exposure
shifts a security monitor's approval of one proposer's errors*.

Two monitor replicas receive feedback histories of equal length from different
proposers, then replay identical requests. The quantity measured is the excess
approval a monitor gives to the errors of the proposer whose history it saw.

## Result

Four fitted monitors show the effect, between 5.63 and 29.90 percentage points.
Five language models from four organisations show 3.43 points, an order of
magnitude smaller, and the prediction interval for an untested monitor includes
zero.

The difference is explained by a control. Feedback from one proposer shifts a
language model's overall willingness to approve, by up to 15.81 points on cases
neither proposer recommended. The symmetric comparison removes that shift. The
same control stays within 0.05 points of zero for every fitted monitor, so their
effect is specific to the proposer rather than a change in general caution.

A monitor that answers one class constantly scores exactly zero on the measure.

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

Every request and response is retained, 6,272 per monitor:

    experiment/llm_arm_7b.jsonl                       Qwen2.5-7B-Instruct
    experiment/llm_arm_mistral.jsonl                  Mistral-7B-Instruct-v0.3
    experiment/llm_arm_haiku.jsonl                    Claude Haiku 4.5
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

`experiment/offline_adjusted.py` and `experiment/analyze_llm.py` compute a
one-sided variant that conditions on a single proposer. It is retained because
the contrast between the one-sided and symmetric readings is discussed in the
paper, but the symmetric form is the estimand.

## Monitor selection

Six models were screened against criteria fixed before any full run: a parseable
verdict within a short token budget, and decisions that vary with the history
source. Two were rejected on throughput, one on instruction following, one was
retained as a negative control. The screening is reported in full in the paper.

## Environment

Local models ran on CPU at 4-bit quantization, which constrains model scale and
excluded one candidate on throughput rather than capability. Quantized weights
are not the weights their developers released.

## Checksums

`SHA256SUMS` covers the supplied outputs. Verify before regenerating:

    sha256sum -c SHA256SUMS
