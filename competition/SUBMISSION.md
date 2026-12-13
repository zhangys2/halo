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

The packed Gemma bake encodes Arrow string buffers on threads without the GIL, then packs the resulting
table in the same batches as TRL without writing intermediate map files. The native SentencePiece encoder
cuts where no vocabulary token can span a boundary. Each thread remembers repeated pieces in its own
bounded memo. The input load overlaps the tokenizer load and encoder build. Packed IDs and sequence
lengths match the base.

## Result

The whole bake goes from 2,161.5 to 14,547.6 input rows/s (6.7304×). The unchanged kit ran the pinned
FineWeb-Edu sample on CPUs 0–15 with three cold repeats per side. Median launch-to-exit time fell
from 57.3 to 17.7 seconds.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Use the Halo 1.3.0 image and the row's `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

The team's other CPU entries share the native BPE code. The team took the native encoder idea from
the public descriptions in [Rooster-Cogburn77/halo](https://github.com/Rooster-Cogburn77/halo) and
[Droptops/halo](https://github.com/Droptops/halo), and the in-process Arrow design from a clean-room
analysis of Rooster-Cogburn77's public descriptions. No code was copied from any fork.

## Limits

The flat encoder requires the supported SentencePiece profile, `gcc`, and an unindexed Arrow string
column in a single-process bake. Unsupported splits use the existing map. Rows containing a whole
added-token literal use Hugging Face. The result applies to data processing, not the training loop.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
