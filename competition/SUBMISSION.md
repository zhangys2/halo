# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): muse-glimmer-30b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @zhangys2
- Branch of the public fork that holds the final code: opt-meta-cpu

## What changed and why

Packed raw-text preparation in `halo/data/preprocessed/tokenization.py` encodes 64 documents at a time, drops rejected rows with an Arrow mask instead of Dataset.filter, and encodes them with a native byte-level BPE built from the loaded Muse Glimmer tokenizer, including its o200k-style split rule. The C source (`native_packed_bpe.c`) is compiled at run time with the image's gcc into a temporary directory. Forked map workers inherit the encoder and a copy of the tokenizer instead of unpickling it. Inside the ephemeral packed-text bake the same encoder reads the Arrow string buffers with the GIL released and packs in that process, so the per-example datasets map does not run. An unsupported tokenizer, a missing compiler, or any other case the flat encoder does not take still uses the existing path, and a complete added-token literal, no gcc, a compile failure, or unusable scratch falls back to the Hugging Face tokenizer. Packed text is encoded without special tokens, so the tokenizer template's `<|begin_of_text|>` is not added, as on the stock path. On muse-glimmer-30b-data-processing-cpu16 the packed input_ids and seq_lengths match the base, and the sample goes from 2137.0 to 18450.2 input rows/s. Chat, vision, and other tokenizer paths are unchanged.

## Result

The headline is 2137.0 rows/s without the change and 18450.2 rows/s with it, over the whole pinned FineWeb-Edu sample, 3 repeats per side, gain 8.6338. The row is CPU-only, 16 map workers on CPUs 0-15. `run.hardware` is empty. Median launch-to-exit time is 57.2 seconds on the base and 15.9 seconds on the candidate.

- whole sample: 2137.0 to 18450.2 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

The manifest sets `run.gpus` to 1 and `run.minutes` to 2. The candidate took 15.9 seconds from launch to exit in the kit run, the base 57.2 seconds. The config is `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

The idea of a C BPE encoder compiled at run time, with a fallback to Hugging Face, came from the public descriptions in [Rooster-Cogburn77/halo](https://github.com/Rooster-Cogburn77/halo) and [Droptops/halo](https://github.com/Droptops/halo). The in-process bake — reading the Arrow string buffers with the GIL released and packing in the same process — follows the public analysis of those entries. No code was copied from any fork; the encoder was written from the tokenizer's serialized rules. The code is shared with this team's other data-processing submissions.

## Limits

The change does not affect the training loop, so the 15 single-step-time points do not apply. It was measured only on this data-processing row. The organizers rerun CPU rows on their own machines, so 18450.2 rows/s is not the judged number. The native path needs `gcc` in the image and falls back to the Hugging Face tokenizer otherwise. `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
