# Diffusion LoRA training · RTX 5090

[Feature index](../README.en.md) · [한국어](training.md) · [Measurements in CSV](../results.csv)

Krea 2 BF16, batch 1 and LoRA rank 32. Some operation tests shared the GPU with other work. Recheck small differences under controlled conditions.

- **T01–T03** used real weights with 2,560 synthetic input and upstream gradient rows. With TF32 allowed, the median covers 11 interleaved windows of 3 forward, checkpoint recompute and backward cycles each. Optimizer time is excluded.
- **T04–T06** used 2,560 BF16 synthetic input and upstream gradient rows over 11 windows of 3 forward and backward cycles. Q and K used real normalization weights.

**Combined results** · [X04 250 updates and a save](#x04)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [T01 Rank-32 forward and backward kernels](#t01) | Direct | Q projection · 7.445 → 6.083 ms |
| [T02 Reuse frozen projection outputs](#t02) | Direct | MLP down · 18.255 → 13.621 ms |
| [T03 SM120 GEMM for BF16 linear layers](#t03) | Direct | MLP up · 11.552 → 11.588 ms |
| [T04 Fuse query RMSNorm and RoPE](#t04) | Direct | Q 48×128 · 2.8961 → 0.1146 ms |
| [T05 Fuse key RMSNorm and RoPE](#t05) | Direct | K 12×128 · 1.2439 → 0.4023 ms |
| [T06 Fused SwiGLU activation](#t06) | Direct | Width 16,384 · 1.5264 → 0.4329 ms |
| [T07 Avoid explicit K/V expansion in GQA](#t07) | Direct | 1,792 tokens · 0.498 → 0.415 ms |
| [T08 Reuse cuDNN attention results](#t08) | Direct | Block · 17.105 → 16.876 ms |
| [T09 MLP activation staging](#t09) | Direct | 250 updates and save · 355.57 → 345.42 s |
| [T10 Text attention length buckets](#t10) | Check | 89 lengths → 5 shapes |
| [T11 Direct AdamW8bit calls](#t11) | Direct | 45 tensors · 4.5805 → 3.5066 ms |
| [T12 Checkpoint write and revalidation](#t12) | Observation | Write and check · 15.313 → 2.009 s |

<a name="t01"></a>

## T01 · Rank-32 forward and backward kernels

**Direct** · Q projection · 7.445 → 6.083 ms

For LoRA rank 32, use specialized SM120 kernels for adapter up projection, residual addition and input and scale gradients. Keep the backbone projection and recomputation policy fixed.

Q took 7.445 → 6.083 ms, MLP up took 20.099 → 16.749 ms and down took 18.255 → 17.117 ms. In a separate attention block, applying the kernels to Q, gate and output projections cut time from 26.052 to 22.150 ms.

<a name="t02"></a>

## T02 · Reuse frozen projection outputs

**Direct** · MLP down · 18.255 → 13.621 ms

When activation checkpointing replays the forward pass, restore the frozen projection output. Recompute the trainable adapter and discard the saved value after that backward pass.

With T01 disabled, reuse alone took Q from 7.445 to 5.922 ms, MLP up from 20.099 to 15.487 ms and down from 18.255 to 13.621 ms. Weigh saved tensor size against recomputation cost.

<a name="t03"></a>

## T03 · SM120 GEMM for BF16 linear layers

**Direct** · MLP up · 11.552 → 11.588 ms

Enable T01 and T02 and replace BF16 `F.linear` on the backbone with `sm.gemm` using a selected tile. Decide per projection because Q and MLP matrix dimensions differ within a model.

Q took 4.486 → 4.460 ms, MLP up took 11.552 → 11.588 ms and down took 12.241 → 11.675 ms. In 11 intervals, the new tiles won 5, 5 and 8 times respectively. Q and up showed little support for a blanket switch.

<a name="t04"></a>

## T04 · Fuse query RMSNorm and RoPE

**Direct** · Q 48×128 · 2.8961 → 0.1146 ms

Fuse per-head RMS normalization and rotary position embedding for queries in both forward and backward to reduce intermediate tensor traffic.

With 48 heads of width 128, median time for these operations was 2.8961 → 0.1146 ms. All 11/11 intervals improved and output and input gradients matched byte for byte. The 25.26× applies only to query normalization and rotation.

<a name="t05"></a>

## T05 · Fuse key RMSNorm and RoPE

**Direct** · K 12×128 · 1.2439 → 0.4023 ms

Fuse normalization and rotation using the actual key head count. Measure keys separately because the key and query tensors have different sizes.

At 12 heads of width 128, time fell from 1.2439 to 0.4023 ms, a 3.09× speedup. All 11/11 intervals improved with byte-identical output and input gradients.

<a name="t06"></a>

## T06 · Fused SwiGLU activation

**Direct** · Width 16,384 · 1.5264 → 0.4329 ms

Evaluate `SiLU(gate) × up` in one pass and compute both input gradients together in backward. The timing excludes surrounding linear layers.

At width 16,384, time fell from 1.5264 to 0.4329 ms, a 3.53× speedup. All 11/11 intervals improved. Output and both input gradients matched byte for byte.

<a name="t07"></a>

## T07 · Avoid explicit K/V expansion in GQA

**Direct** · 1,792 tokens · 0.498 → 0.415 ms

This synthetic forward-only test excludes backward and recomputation. Call native grouped-query attention (GQA) to share K/V across query heads. Check whether the trainer already requests GQA before estimating savings.

For 1,792 unmasked synthetic tokens with 48 query and 12 K/V heads, time fell from 0.498 to 0.415 ms and avoided 31.5 MiB of explicit expansion. All 11/11 intervals improved with identical output. A trainer already using GQA has no additional gain here.

<a name="t08"></a>

## T08 · Reuse cuDNN attention results

**Direct** · Block · 17.105 → 16.876 ms

Reuse the attention result from the same forward pass during checkpoint recomputation. Both paths use rank-32 kernels, BF16 tiles, fused Q and K operations and Q and gate output reuse.

On a 2,560-row attention block with 81 padding positions, median time over 9 trials was 17.105 → 16.876 ms with 7 wins. Outputs matched. Relative L2 differences in input gradients against the first native run were 0.01374% on baseline repeats and 0.01437% after the change. Gradient equality was not established.

<a name="t09"></a>

## T09 · MLP activation staging

**Direct** · 250 updates and save · 355.57 → 345.42 s

With the BF16 backbone resident on the GPU, stage MLP gate, up and down activations in pinned host memory and prefetch before backward. Buffers used 190 MiB of GPU memory and 5,320 MiB of pinned RAM.

One interval per setting used the same order and random draws for 250 updates and a save. With 20,748 reuses the loop took 355.57 → 345.42 s. Including GPU placement it took 365.40 → 356.90 s. Final weights differed by 1.89% in relative L2. Both runs restored the same checkpoint. Loop timing starts at the first batch. Placement-inclusive timing starts at the initialization marker.

<a name="t10"></a>

## T10 · Text attention length buckets

**Check** · 89 lengths → 5 shapes

Round text lengths up in units of 32 to buckets of 64, 96, 128, 160 and 192. Mask padding or isolate it in independent batch entries.

The 89 distinct lengths became 5 shapes. Across 2 tests of 12 representative lengths, outputs matched in 24/24 cases and outputs plus all 3 gradients matched in 21/24. Maximum relative L2 difference was 7.70 × 10⁻⁷. Run order and cold caches confounded isolated timing.

<a name="t11"></a>

## T11 · Direct AdamW8bit calls

**Direct** · 45 tensors · 4.5805 → 3.5066 ms

Call the same `bitsandbytes` operation used by the SM120 dispatcher directly. Keep the update rule and state representation unchanged.

Over 16 alternating trials on 45 synthetic tensors with matching gradients, median time was 4.5805 → 3.5066 ms with 10 wins. All 1,800 weight, gradient, state and version checks passed, including learning rate changes. Full trainer optimizer timing was not isolated.

<a name="t12"></a>

## T12 · Checkpoint write and revalidation

**Observation** · Write and check · 15.313 → 2.009 s

Compare writes across a virtualization boundary with writes inside the runtime environment using copies of the same serialized checkpoint. Exclude initial copying and run identical integrity checks after each write.

Write time was 11.161 → 1.346 s and verification was 4.153 → 0.663 s. The combined interval improved by 7.62× using unrounded values. Checks covered SHA-256 and 512 optimizer records. The test used 1 run per setting, internal storage first, limiting extrapolation to repeated training.

<a name="x04"></a>

## X04 · 250 updates and a save

**Combined results** · Each row retains the preceding changes. GPU residency and SM120 operations were introduced together. The final stage also overlapped initial buffer allocation with GPU placement. Its isolated effect was not measured.

The Krea 2 test held the unquantized BF16 backbone, 768 resolution setting, batch size 1, rank and alpha 32, and AdamW8bit constant. Each run restored the same weights and optimizer state, performed 250 updates and saved one checkpoint.

| Cumulative changes | Training and save | Speedup vs baseline |
|---|---:|---:|
| 40% CPU offload | 666.85 s | 1.000× |
| GPU-resident backbone and SM120 matrix multiplications and fused operations | 365.40 s | 1.825× |
| Stage MLP outputs in pinned host memory and prefetch for backward | 356.90 s | 1.868× |
| Bucket text attention, streamline AdamW8bit calls, overlap buffer allocation and optimize checkpoint I/O | **312.14 s** | **2.136×** |

The first change saved the most time. Each step reused only its own activations. Text attention grouped lengths in multiples of 32, using masked positions or independent batch entries for padding.

Timing began at the initialization marker, after initial model reads, and covered GPU placement, forward and backward passes, updates and checkpoint publication. Including checkpoint revalidation, the interval fell from 670.59 to 312.71 s. Each configuration ran for one interval. Saved LoRA weights differed from the baseline by 2.45% in relative L2 norm. Sustained speed over a full run and final output quality remain unmeasured.

---

[Feature index](../README.en.md) · [Measurements in CSV](../results.csv)
