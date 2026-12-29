# LLM inference · RTX 5090

[Feature index](../README.en.md) · [한국어](llm.md) · [Measurements in CSV](../results.csv)

L01–L07 use Qwen3-VL-Instruct with NVFP4. L01 covers CPU tokenization. L02–L04 and L07 use text inputs. L05–L06 isolate the output head on hidden states from text, images and video. Sizes are 4B and 8B. L08–L09 use Qwen4-35B-A3B Abliterated DF4 on a Basalt 0.11.0 build with INT8 KV, 1 request at a time, temperature 0, reasoning disabled and draft setting 8.

| Feature | Evidence | Selected measurement |
|---|---|---|
| [L01 Tokenizer routing](#l01) | Check | CPU · 0 token ID mismatches |
| [L02 CUDA Graph and workspace reuse](#l02) | Combined | 4B first token · 19.65 → 5.93 ms |
| [L03 Prefill batch size](#l03) | Direct | 128 tokens × 8 · 3.00× GPU throughput |
| [L04 First-token classification batches](#l04) | Direct | 1 → 16 items · about 262 → 965 items/s |
| [L05 INT8 vocabulary shortlist](#l05) | Direct | 4B head · 500.2 → 270.9 µs |
| [L06 W4A8 shortlist and BF16 rescoring](#l06) | Direct | 4B · 270.9 → 157.2 µs vs INT8 |
| [L07 CUDA memory allocator](#l07) | Direct | English +2.8% · Korean −0.1% |
| [L08 Keep per-layer embeddings in RAM](#l08) | Observation | 512 tokens · 431.5 → 516.65 tokens/s |
| [L09 Speculative decoder](#l09) | Direct | DFlash 2 → MTP · +1.3% decode, slower first content |

<a name="l01"></a>

## L01 · Tokenizer routing

**Check** · CPU · 0 token ID mismatches

Use `tiktoken` for ordinary strings only when the tokenizer configuration and chat template match. Route special markup through the original tokenizer to preserve control tokens.

Token IDs matched on 256,290 ordinary strings, 898 fallback cases and 24 complete conversations. No isolated tokenizer timing was recorded.

<a name="l02"></a>

## L02 · CUDA Graph and workspace reuse

**Combined** · 4B first token · 19.65 → 5.93 ms

Capture the GPU operations for each recurring shape. Update the input buffers and replay the graph with the same workspace. Include new capture costs when shapes change often.

With 512 text tokens, median time to the first token on the CPU fell from 19.6541 to 5.9261 ms on 4B and from 21.4085 to 8.8642 ms on 8B, gains of 3.32× and 2.42× respectively. The two paths ran 21 and 183 times after warmup. Eager execution also rebuilt the workspace on every call.

<a name="l03"></a>

## L03 · Prefill batch size

**Direct** · 128 tokens × 8 · 3.00× GPU throughput

Batch equal-length prompts for parallel language prefill. Select a GEMM kernel for each batch size and use CUDA Graphs for both configurations.

For 4B at 128 tokens, increasing the batch from 1 to 8 raised median batch time from 3.2645 to 8.7149 ms and effective throughput from 284.9 to 853.8 TFLOPS. The 50 CUDA-event trials followed 5 warmups and excluded CPU input preparation, KV writes, the output head and generation.

<a name="l04"></a>

## L04 · First-token classification batches

**Direct** · 1 → 16 items · about 262 → 965 items/s

For single-token labels, select one answer independently per input and stop. Both paths skip KV writes because there is no continuation. Only batch size varies in this comparison.

For 4B at 128 tokens, median times for batches of 1, 2, 4, 8 and 16 were 3.82, 4.37, 5.86, 9.08 and 16.58 ms. Each case ran 61 times in each of 3 processes, including tokenization and answer return. Outputs matched individual calls even in reverse order. Approximate throughput divides batch size by median time.

<a name="l05"></a>

## L05 · INT8 vocabulary shortlist

**Direct** · 4B head · 500.2 → 270.9 µs

When only the top token is needed, score the vocabulary in INT8 and refine likely candidates in BF16. Feed this head and the BF16 reference the same hidden states from the NVFP4 backbone.

Median GPU time from input copy to argmax fell from 500.2 to 270.9 µs for 4B and from 782.4 to 417.2 µs for 8B. The top token matched BF16 at 157/157 positions per model. This test leaves free-running generation quality open.

<a name="l06"></a>

## L06 · W4A8 shortlist and BF16 rescoring

**Direct** · 4B · 270.9 → 157.2 µs vs INT8

Use 4-bit weights and 8-bit activations for candidate selection. Rescore tokens within 12 logits of the estimated maximum in BF16. Scores outside the shortlist remain approximate, so validate distribution-based sampling separately.

INT8 → W4A8 reduced selection time and extra memory from 270.9 to 157.2 µs and 394.1 to 208.7 MiB for 4B, and from 417.2 to 234.8 µs and 630.6 to 333.8 MiB for 8B. Relative to BF16, speedups were 3.18× and 3.33×, with 157/157 top tokens matching per model. L05 and L06 report medians of 11 intervals of 3 replays of 13 states each.

<a name="l07"></a>

## L07 · CUDA memory allocator

**Direct** · English +2.8% · Korean −0.1%

Switch the 4B allocator from native to `cudaMallocAsync` during single-sequence decode with fixed continuations. Keep W4A8 selection and BF16 refinement unchanged.

English rose from 470.4 to 483.4 tokens/s, while Korean went from 484.7 to 484.0 tokens/s. Medians over 11 trials after 3 warmups include CPU token readback. Tokens matched across 92 positions including Chinese. The gain varied by language.

<a name="l08"></a>

## L08 · Keep per-layer embeddings in RAM

**Observation** · 512 tokens · 431.5 → 516.65 tokens/s

Compare an SSD-backed per-layer embedding (PLE) table with a 1,048,576-row cache against keeping the 20.27 GiB table in RAM on Qwen4. NVFP4 experts stayed on the GPU.

With DFlash 2 generating 512 tokens, median decode rose from 431.5 to 516.65 tokens/s and completion fell from 1.309 to 1.097 s. Separate runs used the same input set with 3 SSD requests and 6 RAM requests. Allow for RAM capacity and uneven trial counts. Accuracy was untested.

<a name="l09"></a>

## L09 · Speculative decoder

**Direct** · DFlash 2 → MTP · +1.3% decode, slower first content

Keep the Qwen4 PLE in RAM and the draft setting at 8 while switching the speculative decoder. Measure generation speed and first content separately for long answers.

An A–B–B–A run used 6 responses of 512 tokens per setting. DFlash 2 → MTP raised median decode from 516.4 to 522.95 tokens/s, while first content took 92.95 → 98.67 ms. This comparison is separate from L08.

---

[Feature index](../README.en.md) · [Measurements in CSV](../results.csv)
