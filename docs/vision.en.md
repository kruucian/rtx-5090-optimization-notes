# Vision-language inference · RTX 5090

[Feature index](../README.en.md) · [한국어](vision.md) · [Measurements in CSV](../results.csv)

V01–V05 use Qwen3-VL-4B-Instruct. V06–V08 cover the media path of Qwen4-35B-A3B DF4. Its main vision matrix multiplications use BF16 input and FP32 accumulation. Encoder tests exclude text generation.

**Combined results** · [X01 512-token replies to images and video](#x01) · [X02 RealWorldQA reply time and accuracy](#x02)

| Feature | Evidence | Selected measurement |
|---|---|---|
| [V01 CPU input preparation](#v01) | Combined | 640×480 · 6.60 → 0.32 ms |
| [V02 Integer resize for large images](#v02) | Combined | 765 first tokens · 33.97 → 26.90 s |
| [V03 Mixed-precision vision encoder](#v03) | Direct | 896×896 · 26.74 → 18.45 ms |
| [V04 Shared image features and question batching](#v04) | Combined | 3,000 questions · 28.51 → 14.57 s |
| [V05 Grid and resolution ordering](#v05) | Direct | Same groups of 6 · 14.57 → 13.67 s |
| [V06 RGB8 transfer and GPU patch packing](#v06) | Combined | 512×320 · 6.36 → 5.32 ms |
| [V07 Stream frame pairs](#v07) | Combined | 12-frame encoding · 55.72 → 34.47 ms |
| [V08 Video decoder selection](#v08) | Direct | 1080p · 572.51 → 457.40 ms |

<a name="v01"></a>

## V01 · CPU input preparation

**Combined** · 640×480 · 6.60 → 0.32 ms

Reuse the patch layout for a recurring grid and move final patch rearrangement to the GPU. Change the pixels and question on each of 41 trials per input type on one CPU thread.

Median CPU preparation fell from 6.6045 to 0.3167 ms for 640×480 photos and from 26.3714 to 2.2582 ms for 16-frame video. Token IDs, positions, grids and RGB patches matched in 41/41 cases of each type. Upload time and work moved to the GPU are excluded.

<a name="v02"></a>

## V02 · Integer resize for large images

**Combined** · 765 first tokens · 33.97 → 26.90 s

Use SM120a integer resize at 1,048,576 pixels or above and reuse a validated template. Keep NVFP4, the native allocator and CUDA Graphs fixed. Run RealWorldQA one question at a time.

Across 765 questions, first tokens took 33.9675 → 26.8996 s total and replies capped at 16 tokens took 36.0002 → 29.2757 s. Strings matched 765/765 in both tests. The 583 GPU-resized inputs took 24.5842 → 18.6462 s to first token in total. These figures include template reuse.

<a name="v03"></a>

## V03 · Mixed-precision vision encoder

**Direct** · 896×896 · 26.74 → 18.45 ms

Change only vision arithmetic from BF16 to mixed precision. Hold graph replay, the NVFP4 language model, KV storage and the output head fixed. Time the forward pass from transfer of preprocessed CPU inputs to logits on the CPU.

Median time fell from 26.7377 to 18.4498 ms on an 896×896 photo and from 32.0092 to 23.9898 ms on 16 frames at 448×320. Timing covered 31 and 183 trials after 8 warmups. The selected token matched on both inputs. Full logits and generation quality require separate checks.

<a name="v04"></a>

## V04 · Shared image features and question batching

**Combined** · 3,000 questions · 28.51 → 14.57 s

Replace 6 Chat calls per image with 1 first-token classification batch. Share a single vision pass across 6 independent questions. Skipping KV writes for continuation also contributes to the change, so sharing is not isolated.

On 500 POPE adversarial images with 6 questions each, elapsed time including scheduling fell from 28.51 to 14.57 s, a 1.96× speedup. All 3,000 decisions matched individual calls and 2,644 were correct. Include queueing time in a live service.

<a name="v05"></a>

## V05 · Grid and resolution ordering

**Direct** · Same groups of 6 · 14.57 → 13.67 s

Keep the groups of 6 from V04 intact and schedule matching grids and resolutions together. Compare decisions in the original question order.

Sorting alone took 14.57 → 13.67 s for the same 3,000 questions, a 1.066× speedup. V04 plus sorting reached 2.09× relative to 28.51 s for individual calls. All 3,000 decisions and the count of 2,644 correct answers remained unchanged.

<a name="v06"></a>

## V06 · RGB8 transfer and GPU patch packing

**Combined** · 512×320 · 6.36 → 5.32 ms

Replace host-prepared FP32 patches with RGB8 transfers, GPU normalization and patch packing. Replay a CUDA Graph selected by grid and media type.

An A–B–B–A test used 120 trials per setting on synthetic inputs. Median time was 6.3646 → 5.3171 ms for a 512×320 photo and 6.5526 → 5.4218 ms for a frame pair of the same size. Both paths agreed bitwise even with alternate inputs and reversed temporal order. Graph replay was part of the change.

<a name="v07"></a>

## V07 · Stream frame pairs

**Combined** · 12-frame encoding · 55.72 → 34.47 ms

Replace up-front patch creation for a whole clip with streaming RGB frames in pairs. Use GPU packing from V06. Encoding 96 pairs involved 94 graph replays.

For 8 synthetic videos at 512×320, each setting processed 16 clips. Median patch preparation and encoding after decode took 55.7200 → 34.4745 ms per clip. Encoder outputs matched bitwise across 96 pairs. This timing overlaps V06.

<a name="v08"></a>

## V08 · Video decoder selection

**Direct** · 1080p · 572.51 → 457.40 ms

Choose CPU decode or NVDEC using resolution and total video length. The tested policy used NVDEC at 1920×1080 or above with roughly 1,800,000,000 pixels or more across all frames.

Extracting 60 frames from 1 synthetic 1080p video over 4 runs took a median 572.512 ms on CPU and 457.400 ms on NVDEC. Frames, indices, FPS and canvas matched. On short 512×320 clips over 32 trials, time increased from 8.443 to 45.3645 ms. This separate test covers decode alone.

<a name="x01"></a>

## X01 · 512-token replies to images and video

**Combined results** · These requests include V06 and V07. The V08 1080p decode test used different inputs.

The Qwen4-35B-A3B DF4 vision pipeline transferred RGB8, normalized and packed patches on the GPU, reused CUDA Graphs by grid and media type, and kept vision buffers resident when memory allowed. The main vision matrix multiplications retained BF16 inputs and FP32 accumulation.

| Input | Median first content | Latency reduction | Median completion for 512 tokens |
|---|---:|---:|---:|
| Image | 372 → 205 ms | 44.9% | 1,393 → 1,227 ms |
| Video | 717 → 489 ms | 31.8% | 1,890 → 1,633 ms |

The synthetic inputs measured 512×320 pixels. Videos lasted 6 seconds at 2 sampled frames per second. The same binary alternated the vision optimizations off and on in A–B–B–A order. DFlash 2 was enabled and the media cache was disabled in both configurations. Each configuration had 4 requests per media type. Timing started at request submission and excluded server startup. The combined median decode rate changed by just 0.3%.

<a name="x02"></a>

## X02 · RealWorldQA reply time and accuracy

**Combined results** · This measures the full difference between engines. The accelerated run here also uses a different allocator from V02.

The RealWorldQA comparison covered all 765 questions. The baseline used Hugging Face BF16 with SDPA. The 5090gemm-VL Chat path combined calibrated NVFP4 language projections, mixed-precision vision, GPU image preprocessing and CUDA Graphs.

| Qwen3-VL-Instruct | Total reply time | Speedup | Exact match | Peak PyTorch allocation |
|---|---:|---:|---:|---:|
| 4B | 191.35 → 26.89 s | 7.12× | 71.63 → 69.67% | 8.94 → 4.31 GiB |
| 8B | 259.39 → 44.49 s | 5.83× | 69.28 → 68.63% | 17.06 → 8.39 GiB |

Each call answered one question with up to 16 tokens. Scoring compared the entire answer after trimming whitespace and ignoring case. Timing ran from CPU RGB input through the returned answer, including graph capture for new shapes, excluding model loading and file decoding. **The 4B model lost 15 correct answers overall and the 8B model lost 5.** The comparison changes both engine and precision.

---

[Feature index](../README.en.md) · [Measurements in CSV](../results.csv)
