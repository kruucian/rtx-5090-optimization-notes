# Diffusion inference · RTX 5090

[Feature index](../README.en.md) · [한국어](diffusion.md) · [Measurements in CSV](../results.csv)

Check weight format and actual matrix dimensions before selecting a `sm120_gemm` path. Krea 2 Turbo FP8 uses 8 steps and Ideogram 4.6 uses 12. D05–D10 use the merged BF16 version of Ideogram 4.6. Unless specified, render time covers prompt processing through PNG save after warmup.

**Combined results** · [X03 72 paired renders vs default ComfyUI](#x03)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [D01 Text encoder CUDA Graph](#d01) | Direct | Krea encoder 81.2 → 50.8 ms · 1.012× overall |
| [D02 Cache text refinement and MLP output](#d02) | Direct | 8 calls · 41.29 → 15.98 ms |
| [D03 Krea FP8 kernel selection](#d03) | Direct | 1,120 FP8 calls · 587.2 → 574.5 ms |
| [D04 ConvRot INT8 kernel selection](#d04) | Direct | 2,040 INT8 calls · 931.0 → 856.3 ms |
| [D05 Unrotated two-term INT8 for BF16 projections](#d05) | Direct | 768×1024 · 3.729 → 3.056 s |
| [D06 GPU cache for converted weights](#d06) | Direct | 32 warm pairs · 1.065× aggregate |
| [D07 Partial weight cache refill](#d07) | Check | 34 → 0 reconversions after a resolution switch |
| [D08 Row-specific tiles and accumulation order](#d08) | Direct | Median pairwise speedup 1.057× over 96 pairs |
| [D09 Separate CUDA stream for weight copies](#d09) | Direct | 5.238 → 5.314 s · 1/6 pairs faster |
| [D10 Pinned double buffering](#d10) | Direct | 5.290 → 8.039 s · 0/6 pairs faster |

<a name="d01"></a>

## D01 · Text encoder CUDA Graph

**Direct** · Krea encoder 81.2 → 50.8 ms · 1.012× overall

Capture the Qwen text encoder for matching prompt shapes and update the input on replay. Each model ran 12 pairs at 768×1024 including the first capture.

Median encoder time fell from 81.2 to 50.8 ms on Krea 2 Turbo and from 96.1 to 60.3 ms on Ideogram ConvRot. Speedups over 12 complete renders were 1.012× and 1.001× respectively. Embeddings and RGB matched on all 24 pairs.

<a name="d02"></a>

## D02 · Cache text refinement and MLP output

**Direct** · 8 calls · 41.29 → 15.98 ms

With Krea 2 weights fixed, compute the final text refinement block followed by `txtmlp` once and reuse the result 7 times. Recompute on input or LoRA strength changes. Explicitly clear the cache for in-place weight edits.

With BF16 forward, synthetic 1×128×2560 input and rank 32, 8 calls took a median 41.29 → 15.98 ms. All 10/10 intervals improved. Changing input or strength still matched fresh computation. The GPU was shared during this block test. No render speedup was measured.

<a name="d03"></a>

## D03 · Krea FP8 kernel selection

**Direct** · 1,120 FP8 calls · 587.2 → 574.5 ms

Test extra kernels by matrix shape for Krea 2 Turbo layers already using FP8. At 768×1024, replace 672 of 1,120 FP8 calls. Keep the separate path that splits selected BF16 inputs into an E4M3 leading term and residual with FP32 accumulation.

Median FP8 kernel time excluding setup fell from 587.2 to 574.5 ms in 3 trials. Across 48 matched renders at both resolutions, total time through PNG save improved by 1.0035× with 35 faster pairs. All RGB outputs matched. A separate mixed workload of 64 pairs slowed to 0.977×.

<a name="d04"></a>

## D04 · ConvRot INT8 kernel selection

**Direct** · 2,040 INT8 calls · 931.0 → 856.3 ms

Keep INT8 products and INT32 accumulation on Ideogram 4.6 ConvRot. Select shape-specific kernels for 2,040 large linear calls at 768×1024. Kernel timing excludes input quantization and rotation.

Median kernel time over 3 trials fell from 931.0 to 856.3 ms. Across 48 pairs at both resolutions, the speedup through PNG save was 1.0095× in aggregate, with 34 faster pairs. All RGB outputs matched. A separate mix of 64 pairs reached 1.017×.

<a name="d05"></a>

## D05 · Unrotated two-term INT8 for BF16 projections

**Direct** · 768×1024 · 3.729 → 3.056 s

Hold other optimizations on the merged BF16 model fixed and change only large projection products. Use two INT8 terms without rotation, combine integer partial sums every 1,024 products in FP32 and write BF16 output.

Median render time fell from 3.729 to 3.056 s at 768×1024 and from 4.9635 to 3.971 s at 1024×1024. All 12/12 pairs improved at each size. Median luma SSIM was 0.9551 and 0.9728 respectively. Color, layout and object count can change.

<a name="d06"></a>

## D06 · GPU cache for converted weights

**Direct** · 32 warm pairs · 1.065× aggregate

Keep D05 arithmetic fixed and retain 170 converted weights on the GPU. Subsequent steps or requests using the same weights skip conversion.

Median time was 3.064 → 2.849 s at 768×1024 and 3.950 → 3.733 s at 1024×1024. All 32/32 warm pairs including extra inputs improved. Across 2 runs of 18 renders including startup and loading, the gain was 1.020×. All 36 pairs matched in RGB.

<a name="d07"></a>

## D07 · Partial weight cache refill

**Check** · 34 → 0 reconversions after a resolution switch

Check stream and page state after eviction. Refill only if available space exceeds the missing capacity by at least 2 GiB. Otherwise use the existing computation path.

Evicting 2 GiB required 21 refills and full eviction required 170. After a full refill, switching from square to portrait reduced redundant conversions from 34 to 0. This check counts conversions only.

<a name="d08"></a>

## D08 · Row-specific tiles and accumulation order

**Direct** · Median pairwise speedup 1.057× over 96 pairs

Keep the D06 cache and change only the row-specific kernel. Combine in integer arithmetic first only when row norms bound every integer partial sum to an absolute value of 2²⁴ or less. Otherwise recompute in the original FP32 addition order.

Median pairwise speedups were 1.079× at 768×1024 and 1.042× at 1024×1024. Of 96 pairs, 95 improved and all RGB outputs matched D06. One baseline render took 16.54 s, raising the aggregate speedup to 1.100× versus the pairwise median of 1.057×.

<a name="d09"></a>

## D09 · Separate CUDA stream for weight copies

**Direct** · 5.238 → 5.314 s · 1/6 pairs faster

Move only the copy to a separate CUDA stream when an empty cache forces all 170 weights to reload on each render.

Median time through PNG save went from 5.238 to 5.314 s and CPU copy calls took 2.000 → 2.070 s. Only 1 of 6 pairs improved, so the original copy method stayed in use.

<a name="d10"></a>

## D10 · Pinned double buffering

**Direct** · 5.290 → 8.039 s · 0/6 pairs faster

In another full reload of 170 weights per request, alternate between 2 pinned host buffers totaling 243 MiB.

Median CPU copy time fell from 2.000 to 1.832 s, but time through PNG save rose from 5.290 to 8.039 s. All 6 pairs slowed, so this path was dropped. The training experiment transfers activations, a different workload.

<a name="x03"></a>

## X03 · 72 paired renders vs default ComfyUI

**Combined results** · This compares default ComfyUI with format-specific SM120 paths. D03 and D04 test extra kernels on already accelerated paths. D05 keeps the other optimizations enabled while varying the BF16 product.

| Model | Resolution | 12 renders, default ComfyUI → optimized | Speedup | Median luma SSIM |
|---|---|---:|---:|---:|
| Krea 2 Turbo FP8 | 768×1024 | 40.487 → 25.110 s | 1.61× | 0.9517 |
| Krea 2 Turbo FP8 | 1024×1024 | 52.488 → 34.097 s | 1.54× | 0.9543 |
| Ideogram 4.6 ConvRot INT8 | 768×1024 | 30.930 → 24.337 s | 1.27× | 0.9658 |
| Ideogram 4.6 ConvRot INT8 | 1024×1024 | 37.075 → 30.612 s | 1.21× | 0.9683 |
| Ideogram 4.6 merged BF16 | 768×1024 | 51.024 → 36.707 s | 1.39× | 0.9709 |
| Ideogram 4.6 merged BF16 | 1024×1024 | 66.658 → 47.583 s | 1.40× | 0.9618 |

Batch size was 1, with 8 steps for Krea and 12 for Ideogram. Each row used 12 paired seeds and crossed execution order. Timing included prompt processing, sampling, VAE decoding and PNG saving after model load. All 72 pairs improved. SSIM measures structural similarity. Approximate arithmetic can still change object count or layout at the same seed.

---

[Feature index](../README.en.md) · [Measurements in CSV](../results.csv)
