# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @zhangys2
- Branch of the public fork that holds the final code: opt-gemma-cpu

## What changed and why

Packed raw-text preparation in `halo/data/preprocessed/tokenization.py` encodes 64 documents at a time, drops rejected rows with an Arrow mask instead of Dataset.filter, and encodes them with a native BPE built from the loaded Gemma 4 tokenizer (SentencePiece style: spaces become the ▁ character, one merge pass over the whole document, byte fallback for unknown characters). A minimum tree picks the next merge. The C source (`native_packed_bpe.c`) is compiled at run time with the image's gcc into a temporary directory. Forked map workers inherit the encoder and a copy of the tokenizer instead of unpickling it. Any unsupported case (other tokenizer, a complete added-token literal in the text, no gcc, compile failure, unusable scratch) falls back to the Hugging Face tokenizer. On gemma4-26b-a4b-data-processing-cpu16 the packed input_ids and seq_lengths match the base, and the sample goes from 2290.7 to 7433.8 input rows/s. Chat, vision, and other tokenizer paths are unchanged.

## Result

The headline is 2301.9 rows/s without the change and 9807.8 rows/s with it, over the whole pinned FineWeb-Edu sample, 3 repeats per side, gain 4.2607. The row is CPU-only, 16 map workers on CPUs 0-15. `run.hardware` is empty. Median launch-to-exit time is 54.5 seconds on the base and 21.1 seconds on the candidate.

- whole sample: 2301.9 to 9807.8 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

The manifest sets `run.gpus` to 1 and `run.minutes` to 2. The candidate took 21.1 seconds from launch to exit in the kit run. The config is `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

The idea of a C BPE encoder compiled at run time, with a fallback to Hugging Face, came from the public descriptions in [Rooster-Cogburn77/halo](https://github.com/Rooster-Cogburn77/halo) and [Droptops/halo](https://github.com/Droptops/halo). No code was copied from any fork; the encoder was written from the tokenizer's serialized rules. The code is shared with this team's other data-processing submissions.

## Limits

The change does not affect the training loop, so the 15 single-step-time points do not apply. It was measured only on this data-processing row. The organizers rerun CPU rows on their own machines, so 9807.8 rows/s is not the judged number. The native path needs `gcc` in the image and falls back to the Hugging Face tokenizer otherwise. `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
