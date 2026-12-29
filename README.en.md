# RTX 5090 optimization notes

[한국어](README.md) · [Measurements in CSV](results.csv)

These notes cover **39 features and 4 combined comparisons** measured on one GeForce RTX 5090 with 32 GB. Follow a feature to see when to use it, what changed, the timing boundary and the checks performed.

[LLM inference (9)](docs/llm.en.md) · [Vision-language inference (8)](docs/vision.en.md) · [Diffusion inference (10)](docs/diffusion.en.md) · [Diffusion LoRA training (12)](docs/training.en.md)

## End-to-end performance and quality

| Comparison | Result |
|---|---|
| [X01 512-token replies to images and video](docs/vision.en.md#x01) | Qwen4 video first content 717 → 489 ms |
| [X02 RealWorldQA reply time and accuracy](docs/vision.en.md#x02) | 4B 7.12× · 15 fewer correct answers |
| [X03 72 paired renders vs default ComfyUI](docs/diffusion.en.md#x03) | 1.21–1.61× through PNG save |
| [X04 250 updates and a save](docs/training.en.md#x04) | 666.85 → 312.14 s · 2.136× |

**Direct** compares a specific setting within a test. **Combined** changes several settings together. **Observation** has limited repetition or ordering controls. **Check** covers agreement or counts only. Speedups with overlapping boundaries cannot be multiplied.

## [LLM inference](docs/llm.en.md)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [L01 Tokenizer routing](docs/llm.en.md#l01) | Check | CPU · 0 token ID mismatches |
| [L02 CUDA Graph and workspace reuse](docs/llm.en.md#l02) | Combined | 4B first token · 19.65 → 5.93 ms |
| [L03 Prefill batch size](docs/llm.en.md#l03) | Direct | 128 tokens × 8 · 3.00× GPU throughput |
| [L04 First-token classification batches](docs/llm.en.md#l04) | Direct | 1 → 16 items · about 262 → 965 items/s |
| [L05 INT8 vocabulary shortlist](docs/llm.en.md#l05) | Direct | 4B head · 500.2 → 270.9 µs |
| [L06 W4A8 shortlist and BF16 rescoring](docs/llm.en.md#l06) | Direct | 4B · 270.9 → 157.2 µs vs INT8 |
| [L07 CUDA memory allocator](docs/llm.en.md#l07) | Direct | English +2.8% · Korean −0.1% |
| [L08 Keep per-layer embeddings in RAM](docs/llm.en.md#l08) | Observation | 512 tokens · 431.5 → 516.65 tokens/s |
| [L09 Speculative decoder](docs/llm.en.md#l09) | Direct | DFlash 2 → MTP · +1.3% decode, slower first content |

## [Vision-language inference](docs/vision.en.md)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [V01 CPU input preparation](docs/vision.en.md#v01) | Combined | 640×480 · 6.60 → 0.32 ms |
| [V02 Integer resize for large images](docs/vision.en.md#v02) | Combined | 765 first tokens · 33.97 → 26.90 s |
| [V03 Mixed-precision vision encoder](docs/vision.en.md#v03) | Direct | 896×896 · 26.74 → 18.45 ms |
| [V04 Shared image features and question batching](docs/vision.en.md#v04) | Combined | 3,000 questions · 28.51 → 14.57 s |
| [V05 Grid and resolution ordering](docs/vision.en.md#v05) | Direct | Same groups of 6 · 14.57 → 13.67 s |
| [V06 RGB8 transfer and GPU patch packing](docs/vision.en.md#v06) | Combined | 512×320 · 6.36 → 5.32 ms |
| [V07 Stream frame pairs](docs/vision.en.md#v07) | Combined | 12-frame encoding · 55.72 → 34.47 ms |
| [V08 Video decoder selection](docs/vision.en.md#v08) | Direct | 1080p · 572.51 → 457.40 ms |

## [Diffusion inference](docs/diffusion.en.md)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [D01 Text encoder CUDA Graph](docs/diffusion.en.md#d01) | Direct | Krea encoder 81.2 → 50.8 ms · 1.012× overall |
| [D02 Cache text refinement and MLP output](docs/diffusion.en.md#d02) | Direct | 8 calls · 41.29 → 15.98 ms |
| [D03 Krea FP8 kernel selection](docs/diffusion.en.md#d03) | Direct | 1,120 FP8 calls · 587.2 → 574.5 ms |
| [D04 ConvRot INT8 kernel selection](docs/diffusion.en.md#d04) | Direct | 2,040 INT8 calls · 931.0 → 856.3 ms |
| [D05 Unrotated two-term INT8 for BF16 projections](docs/diffusion.en.md#d05) | Direct | 768×1024 · 3.729 → 3.056 s |
| [D06 GPU cache for converted weights](docs/diffusion.en.md#d06) | Direct | 32 warm pairs · 1.065× aggregate |
| [D07 Partial weight cache refill](docs/diffusion.en.md#d07) | Check | 34 → 0 reconversions after a resolution switch |
| [D08 Row-specific tiles and accumulation order](docs/diffusion.en.md#d08) | Direct | Median pairwise speedup 1.057× over 96 pairs |
| [D09 Separate CUDA stream for weight copies](docs/diffusion.en.md#d09) | Direct | 5.238 → 5.314 s · 1/6 pairs faster |
| [D10 Pinned double buffering](docs/diffusion.en.md#d10) | Direct | 5.290 → 8.039 s · 0/6 pairs faster |

## [Diffusion LoRA training](docs/training.en.md)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [T01 Rank-32 forward and backward kernels](docs/training.en.md#t01) | Direct | Q projection · 7.445 → 6.083 ms |
| [T02 Reuse frozen projection outputs](docs/training.en.md#t02) | Direct | MLP down · 18.255 → 13.621 ms |
| [T03 SM120 GEMM for BF16 linear layers](docs/training.en.md#t03) | Direct | MLP up · 11.552 → 11.588 ms |
| [T04 Fuse query RMSNorm and RoPE](docs/training.en.md#t04) | Direct | Q 48×128 · 2.8961 → 0.1146 ms |
| [T05 Fuse key RMSNorm and RoPE](docs/training.en.md#t05) | Direct | K 12×128 · 1.2439 → 0.4023 ms |
| [T06 Fused SwiGLU activation](docs/training.en.md#t06) | Direct | Width 16,384 · 1.5264 → 0.4329 ms |
| [T07 Avoid explicit K/V expansion in GQA](docs/training.en.md#t07) | Direct | 1,792 tokens · 0.498 → 0.415 ms |
| [T08 Reuse cuDNN attention results](docs/training.en.md#t08) | Direct | Block · 17.105 → 16.876 ms |
| [T09 MLP activation staging](docs/training.en.md#t09) | Direct | 250 updates and save · 355.57 → 345.42 s |
| [T10 Text attention length buckets](docs/training.en.md#t10) | Check | 89 lengths → 5 shapes |
| [T11 Direct AdamW8bit calls](docs/training.en.md#t11) | Direct | 45 tensors · 4.5805 → 3.5066 ms |
| [T12 Checkpoint write and revalidation](docs/training.en.md#t12) | Observation | Write and check · 15.313 → 2.009 s |

## Reading the measurements

[Measurements in CSV](results.csv) uses `feature_id` for the entries above and `evidence` for the comparison type. IDs starting with X denote combined results. L01 checks token agreement only and has no timing row. V05 has separate rows for the combined gain over single calls and the sorting gain over groups of 6.

Speedup divides baseline by variant for time, and variant by baseline for throughput. Values below 1 indicate a slowdown. Memory, accuracy and counts have no speedup. Ratios of totals, ratios of medians and medians of paired ratios can differ.
