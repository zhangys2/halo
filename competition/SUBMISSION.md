# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @zhangys2
- Branch of the public fork that holds the final code: opt-nemotron-cpu

## What changed and why

For eligible single-file local Parquet packed-text bakes (BFD, text mode, HF tokenizer, no held-out split, num_shards=1), halo/data/preprocessed/packed_parquet.py streams 1,000-row Arrow record batches while overlapping GCC compilation and initial decode with tokenizer loading, encodes rows in threads with the GIL released using the native C byte-level BPE encoder built from the live Nemotron byte-level BPE tokenizer (native_packed_bpe.c), packs each 1,000-kept-document group natively in C (pack_bfd, matching TRL's _pack_bfd / _SegmentTree semantics), and writes Arrow int32 columns directly through stamp_prepared_dataset with no map cache or fork pickling. Any unsupported source, config, tokenizer, missing gcc, or probe mismatch falls back to the existing bake path; rare declined documents fall back to Hugging Face. On nemotron-3.5-lightning-data-processing-cpu16 all packed input_ids and seq_lengths digests match the base, and throughput goes from 2394.6 to 52410.9 input rows/s (21.8873x; median launch-to-exit 51.5s to 11.6s). Chat, vision, and unsupported tokenizer or dataset paths are unchanged.

## Result

The headline is 2394.6 rows/s without the change and 52410.9 rows/s with it, over the whole pinned FineWeb-Edu sample, 3 repeats per side, gain 21.8873 (+2088.73%). The row is CPU-only, 16 map workers on CPUs 0-15. `run.hardware` is empty. Median launch-to-exit time is 51.5 seconds on the base and 11.6 seconds on the candidate.

- whole sample: 2394.6 to 52410.9 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

The manifest sets `run.gpus` to 1 and `run.minutes` to 2. The candidate took 11.6 seconds from launch to exit in the kit run. The config is `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

The runtime-compiled C BPE encoder with Hugging Face fallback came from public descriptions in [Rooster-Cogburn77/halo](https://github.com/Rooster-Cogburn77/halo) and [Droptops/halo](https://github.com/Droptops/halo). The in-process Arrow bake followed our clean-room study of Rooster-Cogburn77's public descriptions, and the streamed Parquet-to-native-encode-and-pack pipeline draws on public descriptions from [James-Begin/halo](https://github.com/James-Begin/halo) and [alexgaoth/halo](https://github.com/alexgaoth/halo). No code was copied from any fork; all code was written independently and differential-tested against Hugging Face and TRL's `_pack_bfd`.

## Limits

The change does not affect the training loop, so single-step-time points do not apply. Measured only on nemotron-3.5-lightning-data-processing-cpu16, not the tokenization row or a GPU training step. Organizers rerun CPU rows on their own machines, so 52410.9 rows/s is not the judged number. The fused Parquet path is narrowly gated to single-file local Parquet (no Hugging Face schema metadata), text mode, HF tokenizer backend, BFD packing, no held-out split, num_shards=1, no completion-only training, no VLM/image columns, string/large_string text column, and available gcc; all other inputs decline to the regular bake path. Documents containing a complete added-token literal or a piece over 128 bytes fall back to Hugging Face. `final_review` is false.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
