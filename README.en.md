# RTX 5090 optimization notes

[한국어](README.md) · [Measurements in CSV](results.csv)

These measurements come from a single GeForce RTX 5090 with 32 GB of VRAM. Each comparison uses its own baseline. The tables separate individual operations, request latency and complete training intervals.

| Bottleneck | What to try | Observed change |
|---|---|---|
| First token on repeated text shapes | Replay a CUDA Graph and reuse the workspace | 19.65 → 5.93 ms |
| Multiple questions about one image | Share vision features across independent questions | 1.96× throughput with 3,000 identical decisions |
| Time to first response on video | Transfer RGB, build patches on the GPU and reuse graphs | 717 → 489 ms |
| Repeated linear layers in diffusion | Select SM120 kernels by weight format and matrix shape | 1.21–1.61× through PNG save |
| Transfers and recomputation in LoRA training | Keep weights on the GPU, reuse activations and streamline checkpoint I/O | 666.85 → 312.14 s for 250 updates and a save |

## 1. LLM inference

### Repeated input shapes

The text-only test fed 512 tokens to Qwen3-VL-Instruct and timed the first decoded token returned to the CPU. Replaying a CUDA Graph also kept the workspace alive.

| Model | Eager execution with repeated setup | Graph and workspace reuse | Speedup |
|---|---:|---:|---:|
| 4B | 19.65 ms | 5.93 ms | 3.32× |
| 8B | 21.41 ms | 8.86 ms | 2.42× |

Both paths used NVFP4. These are medians of 21 and 183 timed requests respectively after warmup. The gain includes workspace reuse. When input shapes change frequently, include the cost of capturing new graphs.

### Vocabulary scoring

For greedy decoding, use 4-bit weights and 8-bit activations (W4A8) to shortlist tokens. Recompute candidates within 12 logits of the estimated maximum in BF16.

| Model | BF16 head | W4A8 shortlist and BF16 rescoring | Same top token |
|---|---:|---:|---:|
| 4B | 500.2 µs | 157.2 µs | 157/157 |
| 8B | 782.4 µs | 234.8 µs | 157/157 |

Both heads received the same hidden states from the NVFP4 backbone. Times are medians over 11 GPU timing intervals, covering the input copy through argmax. Scores outside the shortlist remain approximate. Validate the full distribution separately if the application needs it.

### Longer answers

On Qwen4-35B-A3B Abliterated DF4, switching speculative decoding from **DFlash 2 to MTP** raised median decode throughput by 1.3%, from 516.4 to 523.0 tokens/s. Time to first content rose from 92.95 to 98.67 ms. The small difference gives little reason to prefer one method across workloads.

- The Basalt 0.11.0 build kept NVFP4 experts on the GPU, the 20.27 GiB per-layer embedding table in system RAM and the KV cache in INT8.
- One request at a time, draft setting 8, temperature 0, reasoning disabled and 512 generated tokens per response. An A–B–B–A sequence gave six text requests per configuration.

## 2. Vision-language inference

### Several questions about one image

On the POPE adversarial split, Qwen3-VL-4B-Instruct answered six questions for each of 500 images. One vision pass supplied six independent language sequences, each returning its own first token.

| Schedule | Time for 3,000 questions | Speedup | Same decisions as individual calls |
|---|---:|---:|---:|
| One question per call | 28.51 s | 1.00× | Baseline |
| Six questions per image | 14.57 s | 1.96× | 3,000/3,000 |
| Six per image, sorted by grid and resolution | 13.67 s | 2.09× | 3,000/3,000 |

All schedules answered 2,644 yes/no questions correctly. Times include scheduling. A live service also needs to account for the wait to form a batch.

### Time to first content

The Qwen4-35B-A3B DF4 vision pipeline transferred RGB8, normalized and packed patches on the GPU, reused CUDA Graphs by grid and media type, and kept vision buffers resident when memory allowed. The main vision matrix multiplications retained BF16 inputs and FP32 accumulation.

| Input | Median first content | Latency reduction | Median completion for 512 tokens |
|---|---:|---:|---:|
| Image | 372 → 205 ms | 44.9% | 1,393 → 1,227 ms |
| Video | 717 → 489 ms | 31.8% | 1,890 → 1,633 ms |

The synthetic inputs measured 512×320 pixels. Videos lasted six seconds at two sampled frames per second. The same binary alternated the vision optimizations off and on in A–B–B–A order with DFlash 2 and the media cache disabled. Each configuration had four image and four video requests. Timing started at request submission and excluded server startup. The combined median decode rate changed by just 0.3%.

In a separate test after video decoding, median patch preparation and encoding fell from 55.72 to 34.47 ms per clip. Encoder output matched bit for bit across 96 frame pairs.

### Speed and accuracy at lower precision

The RealWorldQA comparison covered all 765 questions. The baseline used Hugging Face BF16 with SDPA. The 5090gemm-VL Chat path combined calibrated NVFP4 language projections, mixed-precision vision, GPU image preprocessing and CUDA Graphs.

| Qwen3-VL-Instruct | Total reply time | Speedup | Exact match | Peak PyTorch allocation |
|---|---:|---:|---:|---:|
| 4B | 191.35 → 26.89 s | 7.12× | 71.63 → 69.67% | 8.94 → 4.31 GiB |
| 8B | 259.39 → 44.49 s | 5.83× | 69.28 → 68.63% | 17.06 → 8.39 GiB |

Each call answered one question with up to 16 tokens. Scoring compared the entire answer after trimming whitespace and ignoring case. Timing ran from CPU RGB input through the returned answer, including graph capture for new shapes, excluding model loading and file decoding. **The 4B model lost 15 correct answers overall and the 8B model lost five.** The comparison changes both engine and precision.

## 3. Diffusion inference

Profile the actual large linear layers, then choose `sm120_gemm` kernels by matrix shape and weight format.

- **Krea 2 Turbo FP8** retained the FP8 path. Selected BF16 inputs were approximated with an E4M3 leading term and a residual term, with FP32 accumulation.
- **Ideogram 4.6 ConvRot INT8** used shape-specific kernels with INT8 products and INT32 accumulation.
- **Ideogram 4.6 merged BF16** used an unrotated two-term INT8 approximation for large projections. Integer partial sums were combined in FP32 and the output was stored in BF16.

| Model | Resolution | 12 renders, default ComfyUI → optimized | Speedup | Median luma SSIM |
|---|---|---:|---:|---:|
| Krea 2 Turbo FP8 | 768×1024 | 40.487 → 25.110 s | 1.61× | 0.9517 |
| Krea 2 Turbo FP8 | 1024×1024 | 52.488 → 34.097 s | 1.54× | 0.9543 |
| Ideogram 4.6 ConvRot INT8 | 768×1024 | 30.930 → 24.337 s | 1.27× | 0.9658 |
| Ideogram 4.6 ConvRot INT8 | 1024×1024 | 37.075 → 30.612 s | 1.21× | 0.9683 |
| Ideogram 4.6 merged BF16 | 768×1024 | 51.024 → 36.707 s | 1.39× | 0.9709 |
| Ideogram 4.6 merged BF16 | 1024×1024 | 66.658 → 47.583 s | 1.40× | 0.9618 |

Batch size was one, with eight steps for Krea and twelve for Ideogram. Each row used twelve paired seeds and crossed execution order. Timing included prompt processing, sampling, VAE decoding and PNG saving after model load. All 72 pairs improved. SSIM measures structural similarity. Approximate arithmetic can still change object count or layout at the same seed.

**Check the whole request.** Adding CUDA Graph replay to just the Krea 2 Turbo text encoder cut its median from 81.2 to 50.8 ms. Including initial capture, the speedup over twelve complete renders was only 1.012×.

## 4. Diffusion LoRA training

The Krea 2 test held the unquantized BF16 backbone, 768 resolution setting, batch size one, rank and alpha 32, and AdamW8bit constant. Each run restored the same weights and optimizer state, performed 250 updates and saved one checkpoint.

| Cumulative changes | Training and save | Speedup vs baseline |
|---|---:|---:|
| 40% CPU offload | 666.85 s | 1.000× |
| GPU-resident backbone and SM120 matrix multiplications and fused operations | 365.40 s | 1.825× |
| Stage MLP outputs in pinned host memory and prefetch for backward | 356.90 s | 1.868× |
| Bucket text attention, streamline AdamW8bit calls, overlap buffer allocation and optimize checkpoint I/O | **312.14 s** | **2.136×** |

The first change saved the most time. Each step reused only its own activations. Text attention grouped lengths in multiples of 32, using masked positions or independent batch entries for padding.

Timing began at the initialization marker, after initial model reads, and covered GPU placement, forward and backward passes, updates and checkpoint publication. Including checkpoint revalidation, the interval fell from 670.59 to 312.71 s. Each configuration ran for one interval. Saved LoRA weights differed from the baseline by 2.45% in relative L2 norm. Sustained speed over a full run and final output quality remain unmeasured.

---

In the [CSV](results.csv), speedup is baseline divided by optimized time, or optimized divided by baseline throughput. Ratios use values before display rounding. Accuracy and memory rows leave the speedup column blank.
