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

Packed raw-text preparation in `halo/data/preprocessed/tokenization.py` encodes 64 documents at a time, drops rejected rows with an Arrow mask instead of `Dataset.filter`, and encodes them with a native byte-level BPE built from the loaded Mistral (Tekken) tokenizer. The C source (`native_packed_bpe.c`) is compiled at run time with the image's `gcc` into a temporary directory. Any unsupported case (another tokenizer, a complete added-token literal in the text, no `gcc`, a compile failure, an unusable scratch directory) falls back to the Hugging Face tokenizer. Chat, vision, and other tokenizer paths are unchanged. On `mistral-small-4-data-processing-cpu16` the packed `input_ids` and `seq_lengths` match the base, and the sample goes from 2372.9 to 11909.0 input rows/s.

## Result

The headline is 2372.9 rows/s without the change and 11909.0 rows/s with it, over the whole pinned FineWeb-Edu sample, 3 repeats per side, gain 5.0188. The row is CPU-only, 16 map workers on CPUs 0-15. `run.hardware` is empty. Median launch-to-exit time is 52.1 seconds on the base and 18.3 seconds on the candidate.

- whole sample: 2372.9 to 11909.0 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The manifest sets `run.gpus` to 1 and `run.minutes` to 2. The candidate took 18.3 seconds from launch to exit in the kit run. The config is `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

nothing

## Limits

The change does not affect the training loop, so the 15 single-step-time points do not apply and the entry caps at 85. It was measured only on this data-processing row. The organizers rerun CPU rows on their own machines, so 11909.0 rows/s is not the judged number. The native path needs `gcc` in the image and falls back to the Hugging Face tokenizer otherwise. `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
