# Qwen4-35B-A3B-NVFP4 on DGPP

This documents how DGPP serves
[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on one DGX Spark with the draft model
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
It is not a republished checkpoint. The engine loads both releases as
shipped, with no conversion pass. The architecture, the reasoning levels, the
tool calls and the image inputs are those of the
[FP8 release](Qwen4-35B-A3B-FP8.md).

## The checkpoint, as loaded

The release is 43.6 GiB in 11 shards. The routed experts are NVFP4: 4-bit
codes with one E4M3 scale for each 16 weights and one F32 scale for each
matrix. The n-gram table is E4M3 with one scale, F32 here and BF16 in the FP8
release. The draft layer's experts are one fused pair of BF16 tensors
(`mtp_expert_format: "bf16_fused"`). Every other tensor is BF16.

The engine decodes every expert code exactly and multiplies the experts
against BF16 activations. The template rounds the BF16 weights that a decode
step reads most:

| Weights | Form at load | Key |
|---|---|---|
| Dense projections and output head | FP8, one scale for each 128 × 128 block | `dense_weights` |
| The drafter's block matrices | FP8, the same form | `dflash_weights` |

## Serving

| Template | Nodes | Draft | K/V pool | Slots | Memory plan |
|---|---|---|---|---|---|
| [`cluster_qwen4-35b-a3b_nvfp4_w1`](../../deploy/cluster_qwen4-35b-a3b_nvfp4_w1.example.json) | 1 | DFlash2, 1 to 7 drafts | 1,048,576 tokens, FP8 | 8 | 56.96 GiB |

The template names the model `Qwen4-35B-A3B`. `--no-dflash` serves it without
a draft.

## The DFlash2 drafter

The drafter reads five taps of the target, at layers 19, 23, 27, 31 and 35.
Each tap is the gated input of the attention layer that follows, so the
template sets `dflash_attention_mix`. With the default feature, the mean of
the residual streams, a pass emits about 30 % fewer tokens. The
[feature checks](../mtp.md#dflash2-feature-checks) have the measurements.

With all seven drafts verified, thinking on and the checkpoint's sampling
settings, the engine emits 5.835 tokens a pass on 64 GSM8K problems and 4.456
on 64 HumanEval problems. RadixArk publishes 5.535 and 4.519 for the full
sets. The template draws a sampled request's drafts at 0.87 of its temperature
(`mtp_draft_temperature`), which emits 1.4 % more tokens a pass than 1.0 on a
mix of prompts.

A pass verifies the drafts whose predicted chance of being reached pays for
their row (`mtp_schedule`), for sampled requests as well
(`mtp_schedule_drawn`).

## Validation

- With eight slots the template scored 153/164 on HumanEval, 297/300 on GSM8K
  and 99/100 on schema extraction.
- The API check and the image check pass.
- In the isolation check, a request alone and the same request beside seven
  others produced different text at equal token counts, as on the FP8
  release's templates.

The release has not been compared with a Python reference.

## Measurements

C is the number of concurrent requests. Decode rates count only engine decode
steps and span five class medians of `timed_load.py`, greedy, 256 tokens a
reply. Cold prefill is `serve_prefill_probe.py`'s median of three.

| | One Spark |
|---|---|
| C1 decode, tokens/s | 83.7–190.1 |
| C2 decode, tokens/s | 124.3–295.7 |
| C4 decode, tokens/s | 188.3–312.7 |
| C8 decode, tokens/s | 259.0–420.1 |
| Cold prefill at 2K / 8K / 32K, seconds | 0.650 / 2.447 / 9.892 |
