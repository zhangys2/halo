# Submission

- **Track:** `ft-gemma`
- **Model:** `google/gemma-4-26B-A4B-it`
- **Team lead:** @zhangys2
- **Public fork branch:** `ft-gemma`
- **Best-use track:** Best Use of Modal (`modal`)

## What changed and why

We fine-tuned Gemma 4 in Halo to write self-contained, executable Python for SVI volatility calibration and American option pricing with discrete dividends. The release uses 1,914 frozen examples and 480 additional Task B examples that passed a numerical verifier. The additional examples use prompts absent from the original training mix and were sampled from our previous model (SFT v2, checkpoint-171). A single generated program is scored against trusted references in a Landlock sandbox.

## Result

Mean exact pass rate on the frozen 200-case split: **0.125 → 0.7166666666666667** over seeds 42, 43, and 44. Bare Gemma passed 25 of 200 on each seed; 133 to 139 of its 200 answers per seed hit the 1,536-token cap (the selected model: 0 to 3). The selected model passed 143, 143, and 144 of 200 (rates 0.715, 0.715, and 0.72). One H200, batch 32, 1,536-token cap, temperature 0.6, top-p 0.95, pinned Halo image and the unchanged no-thinking template. Bare Gemma ran on HF Jobs; the selected model ran on Modal. All outputs were scored locally under Landlock.

For Best Use of Modal, we used H200 workers for SFT v3, paired final generation, and the clean-checkout smoke. A CPU worker merged the checkpoint into a private Modal Volume, which a fresh worker verified before the smoke.

## How to reproduce

```bash
python quant/cloud/eval_release.py --model zhangys1/halo-gemma-4-26b-quant-sft-v3 --seed 42
```

The command regenerates the 200 held-out items from the public seed ranges in `quant/schema.py` (Task A 20000-20059, Task B 10000-10139) with `quant.gen` and `quant.attach_reference`, which need only numpy and scipy, and refuses to run unless the generated parameters have sha256 `98f21d8463ebc98de14801402a0615a55884a8654b8377b1eea987b9c4252931`. No eval file is committed. Use the pinned public Halo image on one H200 with Landlock. On a host without Landlock the command stops; `--allow-unsandboxed` runs it anyway, executing model-written code without isolation, so use that only in a disposable container.

Reference solutions are computed at run time. With numpy 2.5.5 and scipy 1.18.1 the file is byte-identical to the one behind the reported scores (sha256 `9ebaf0c740d737c875c69d5aca206cc72587996cb61a6cb064b719bf821935e7`). In the pinned image (numpy 2.4.6, scipy 1.17.1) the file differs, but every reference value the scorer reads agrees to within 4e-7, although the fitted SVI parameters, which it does not read, can differ more. Generated programs also run on the host's numpy and scipy, so a single item can change verdict between environments: re-running seed 42 gave 143 of 200 in the pinned image and 144 when the same outputs were scored again under Landlock with the newer libraries. Repeat with seeds 43 and 44 and the bare Gemma model ID for comparison. The release repositories must be public before the token-free command can fetch their artifacts.

## What it builds on

[Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) and [Halo](https://github.com/whitecircle/halo).

## Limits

The benchmark is synthetic and does not certify production pricing. Against SFT v2, Task B improved on both promotion gates, while Task A declined from 56 to 55 of 60 on the matched median and from 13 to 11 of 15 on OOD. The selected model missed our preset development gate on Task A (14 of 15, 15 required), as did two weight blends and three later retrains; we waived that requirement before opening any final set.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
