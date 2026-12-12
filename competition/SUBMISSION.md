# Submission

- **Track:** `ft-gemma`
- **Model:** `google/gemma-4-26B-A4B-it`
- **Team lead:** @zhangys2
- **Public fork branch:** `ft-gemma`
- **Best-use track:** Best Use of Modal (`modal`)

## What changed and why

We fine-tuned Gemma 4 in Halo to write self-contained, executable Python for SVI volatility calibration and American option pricing with discrete dividends. This release keeps the 2,394-row SFT v3 corpus byte-identical and adds 1,497 rows that passed the same hardened numerical verifier: 1,114 written by a DeepSeek V4.1 Flash teacher through Mistral's Batch API, and 383 sampled from SFT v3 on 1,200 newer Task B prompts. No added prompt appears in any evaluation set and no prompt appears twice in the mix. Task A was held at 33.08% of the mix, against 30.79% in v3, because earlier runs lost Task A whenever its share fell. A single generated program is scored against trusted references in a Landlock sandbox.

## Result

Mean exact pass rate on the frozen 200-case split: **0.125 → 0.8583333333333333** over seeds 42, 43, and 44. v5 passed 170, 174, and 171 of 200 (rates 0.85, 0.87, and 0.855); bare Gemma passed 25 of 200 on each seed, and 133 to 139 of its answers per seed hit the 1,536-token cap. One H200, batch 32, 1,536-token cap, temperature 0.6, top-p 0.95, pinned Halo image and the unchanged no-thinking template. Bare Gemma ran on HF Jobs; v3 and v5 were generated in a single shared Modal job with matched settings. All outputs were scored locally under Landlock.

The switch from v3 (143/143/144, mean 0.7166666666666667) was decided on a separate 200-case development set, 60 Task A and 140 Task B, frozen before any data work. The promotion rule was fixed before training: win on all three seeds, gain at least 8 of 200 on the mean, and lose no more than 3 of 60 on Task A. On that set v3 passed 135/153/149 and v5 passed 165/173/164, with Task A rising from a mean of 55.0 to 57.3 of 60. v5 was trained once and was not tuned against the dev set. The held-out 200 had already been used to report v3, and v5 was run on it only after the dev decision, so it is not untouched for this line of models.

For Best Use of Modal, we used H200 workers for SFT v5, 1,200 Task B samples from v3, twelve paired evaluation runs, and the clean-checkout smoke. A CPU worker merged the checkpoint into a private Modal Volume, which a fresh worker rehashed and verified before the smoke.

## How to reproduce

```bash
python quant/cloud/eval_release.py --model zhangys1/halo-gemma-4-26b-quant-sft-v5 --seed 42
```

The training mix is rebuilt from public files with `quant/cloud/build_release_mix_v5.py --prefix <v3 train.jsonl> --added <v5 added-rows.jsonl> --output train.jsonl`; it refuses to write unless the result hashes to `ad0046d879404e1bca4378e2773a72baa4e55790b76d8567da3d7999c929f6a5` with 3,891 unique prompts and 1,287 Task A rows.

The eval command regenerates the 200 held-out items from the public seed ranges in `quant/schema.py` (Task A 20000-20059, Task B 10000-10139) with `quant.gen` and `quant.attach_reference`, which need only numpy and scipy, and refuses to run unless the generated parameters have sha256 `98f21d8463ebc98de14801402a0615a55884a8654b8377b1eea987b9c4252931`. The 200 cases are also published, for scoring only, at https://huggingface.co/datasets/zhangys1/halo-quant-sft-v5-data/blob/main/eval/heldout_200.jsonl (sha256 `9ebaf0c740d737c875c69d5aca206cc72587996cb61a6cb064b719bf821935e7`); `eval_command` still regenerates and checks them as described, so a run does not depend on that download, and the training corpus shares no prompt with them. Use the pinned public Halo image on one H200 with Landlock. On a host without Landlock the command stops; `--allow-unsandboxed` runs it anyway, executing model-written code without isolation, so use that only in a disposable container.

Reference solutions are computed at run time. With numpy 2.5.5 and scipy 1.18.1 the file is byte-identical to the one behind the reported scores (sha256 `9ebaf0c740d737c875c69d5aca206cc72587996cb61a6cb064b719bf821935e7`). In the pinned image (numpy 2.4.6, scipy 1.17.1) the file differs, but every reference value the scorer reads agrees to within 4e-7, although the fitted SVI parameters, which it does not read, can differ more. Generated programs also run on the host's numpy and scipy, so a single item can change verdict between environments: for v3, re-running seed 42 gave 143 of 200 in the pinned image and 144 when the same outputs were scored again under Landlock with the newer libraries. Repeat with seeds 43 and 44 and the bare Gemma model ID for comparison. The release repositories must be public before the token-free command can fetch their artifacts.

**End-to-end check (Dec 11).** Downloading the public repo anonymously and running the command above on a fresh Modal H200 took 19 minutes including the model download and reproduced 170 of 200 at seed 42 (Task A 58/60, Task B 112/140). Because Modal lacks Landlock, that check used the frozen eval file with the unisolated scorer in the pinned image (numpy 2.4.6, scipy 1.17.1), whose reference file differs from the reported one as described above.

## What it builds on

[Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it), [Halo](https://github.com/whitecircle/halo), our [SFT v3 checkpoint](https://huggingface.co/zhangys1/halo-gemma-4-26b-quant-sft-v3) and its [2,394-row corpus](https://huggingface.co/datasets/zhangys1/halo-quant-sft-v3-data), and [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) served through Mistral's Batch API.

## Limits

The benchmark is synthetic and does not certify production pricing. The 1,497 added rows came from two sources mixed together, so how much of the gain each source contributed is untested. Out-of-distribution behaviour was measured for v3 (39 of 60 at seed 42, Task B 28 of 45, Task A 11 of 15) and not for v5, so no OOD claim is made here. v5 was trained once, so run-to-run variance of the recipe itself is not measured; the three evaluation seeds bound decoding noise only.

## Acknowledgment

- Rules read and accepted by: @zhangys2, 2026-12-03
