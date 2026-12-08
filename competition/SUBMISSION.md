# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @zhangys2
- Branch of the public fork that holds the final code: opt-mistral-cpu

## What changed and why

Packed raw-text preparation in `halo/data/preprocessed/tokenization.py` encodes 64 documents at a time with the fast Hugging Face tokenizer, then drops rejected rows with an Arrow mask instead of `Dataset.filter`. Chat, vision, and other tokenizer paths are unchanged. On `mistral-small-4-data-processing-cpu16` the packed `input_ids` and `seq_lengths` match the base, and the sample goes from 2331.4 to 3178.5 input rows/s.

## Result

The headline is 2331.4 rows/s without the change and 3178.5 rows/s with it, over the whole pinned FineWeb-Edu sample, 3 repeats per side, gain 1.3634. The row is CPU-only, 16 map workers on CPUs 0-15. `run.hardware` is empty. Median launch-to-exit time is 53.1 seconds on the base and 41.6 seconds on the candidate.

- whole sample: 2331.4 to 3178.5 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The manifest sets `run.gpus` to 1 and `run.minutes` to 2. A cold measure of the candidate took about 86 seconds. The config is `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

nothing

## Limits

The change does not affect the training loop, so the 15 single-step-time points do not apply and the entry caps at 85. It was measured only on this data-processing row. The organizers rerun CPU rows on their own machines, so 3178.5 rows/s is not the judged number. `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
