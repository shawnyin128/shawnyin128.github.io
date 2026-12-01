---
layout: post
title: "Notes on Speeding Up Inference for Looped Transformers"
date: 2026-12-01 12:12:29 -05:00
slug: optimizing-inference-for-looped-transformers
description: "What repeated weight reads and KV-cache growth mean for decoding, and where caching, batching, and KV compression help."
tags: [System]
---

A looped transformer runs the same group of layers many times. It trades more layers for more passes. Huginn [1] and Ouro [2] are two public examples. The Ouro paper reports that its 1.4B and 2.6B models match standard models of up to 12B parameters on a range of benchmarks.

Do fewer parameters make a looped transformer cheaper to decode? We profiled several looped transformers on one RTX PRO 6000 with a custom Triton decode engine. We measured where the time goes as batch size and context length change, focusing on repeated weight reads and the KV stored for each loop.

<aside class="content-callout content-callout--takeaways" aria-labelledby="key-takeaways">
  <p id="key-takeaways"><strong>Key Takeaways</strong></p>
  <ul>
    <li>Shared weights can still be read from GPU memory on every loop, and cache priorities helped when L2 could hold a substantial fraction of them.</li>
    <li>At long contexts, KV storage limits how far batching can spread Huginn's weight reads, while KV reads dominate Ouro-1.4B's decode time.</li>
    <li>The similarity between later loops in Huginn makes KV sharing worth testing as a way to save memory, while reducing KV reads would cut attention traffic directly.</li>
  </ul>
</aside>

## 1. An I/O Model for Decoding

![Weight reuse and KV-cache storage in a looped transformer]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/schematic.png" | relative_url }})

In Huginn, a token goes through two layers, then through the same four-layer block 32 times, and finally through two more layers. That adds up to 132 layer passes per token using eight layers' worth of weights. In Ouro-1.4B, the loop spans the entire 24-layer stack, which runs four times.

At small batch sizes, decoding often spends most of its time moving data from GPU memory (DRAM in the figures). A simple estimate is to count the bytes read in one decode step and divide by memory bandwidth. There are two main reads. Each pass through the shared block loads the weights that are missing from the on-chip cache. Each request also reads its own KV cache to attend to earlier tokens.

<p style="text-align: center"><strong>Time per step ≈ [T × (&#124;W&#124; − M) + B × K] ÷ memory bandwidth</strong></p>

Here, T is the number of passes through the shared block, &#124;W&#124; is the size of its weights, and M is the effective amount of those weights served from on-chip cache per pass. B is the batch size, and K is the amount of KV each request reads from GPU memory in one step, summed across its layer passes.

The estimate applies to bandwidth-limited decoding after prefill. It uses one effective bandwidth for weights and KV, assumes roughly the same weight traffic on each pass, and counts one output token per request with comparable context lengths. At mixed context lengths, sum the KV reads across requests. We omit the smaller costs of weights outside the shared block, activation traffic, new KV writes, and kernel launches.

Because the batch shares the weight reads, each output token accounts for T × (&#124;W&#124; − M) ÷ B bytes of weights plus K bytes of KV. K measures what a step reads. The amount of KV each request stores is a separate quantity that limits how many requests fit in memory.

At batch 1 with a 512-token context, we estimate that Huginn reads about 107 GB of weights per token, mostly from loading the same block 32 times. At the measured bandwidth of 1.63 TB/s, those reads alone would take about 65.4 ms. That is close to the 67.1 ms we measure for matrix multiplications, out of 70.5 ms for the full step. Sharing reduces the amount of weight data the model needs to store. If the shared block has to come back from GPU memory on each pass, the reads still add up.

We compared decode times for two small LoopFormer [3] configurations with the same number of layer passes. One runs two shared layers 12 times, and the other runs three shared layers eight times. Both execute 24 layer passes per token. The two-layer block has a third fewer weights, yet decode times differ by less than 0.5% across the four configurations we measured. At batch 1 with a 128-token context, the two-layer configuration takes 1.578 ms and the three-layer configuration takes 1.581 ms.

We can cut the amount read per token by keeping more weights on-chip, decoding more requests together, or shrinking the KV cache.

## 2. Keeping Weights in L2

Each pass through the shared layers uses the same weights. We can cut repeated reads if some of those weights stay in the RTX PRO 6000's 128 MiB L2 cache between passes. In the I/O model, that increases M.

We repeatedly scanned a GPU buffer (labeled “block” in the figure) from start to finish. Each point uses a different total buffer size, shown on the horizontal axis. This mimics revisiting the same weights in the same order each loop. It leaves out the actual matrix multiplications and the KV traffic that competes for L2 during decoding. We measured effective read bandwidth and inferred reuse from timing, since we did not collect hardware cache counters.

![Effective read bandwidth versus the total size of the repeatedly scanned GPU buffer]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/lru_cliff.png" | relative_url }})

For buffers of 64–128 MiB, the scans reached 5.0–6.0 TB/s, more than three times the GPU memory read bandwidth. Starting at 144 MiB, the first tested size above L2 capacity, bandwidth fell back to 1.54–1.63 TB/s. This pattern is consistent with least-recently-used (LRU) replacement. The end of one scan can evict the beginning of the buffer, which is exactly where the next scan starts. Giving the same subset of weights higher cache priority on every pass could preserve some of that reuse.

**Testing Cache Priorities in LoopFormer**

We tested this idea on the two LoopFormer configurations from Section 1. The two-layer configuration has 144 MiB of shared weights and the three-layer configuration has 216 MiB. In the decode kernel we gave a prefix of the weight tensors higher L2 priority (`evict_last`) and marked the other weight and KV reads for earlier eviction (`evict_first`). The hints only change cache eviction priority. The outputs were bit-identical to the baseline. The figure shows batch 1 with a 128-token context. We ran each setting in five separate processes, with at most 5% spread between runs.

![Decode speedup versus the size of the cache-priority weight prefix]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/prefix_hint.png" | relative_url }})

Both LoopFormer configurations took about 1.58 ms per token without hints. With 124 MiB of weights marked as high priority, the two-layer configuration dropped to 0.95 ms (1.66× speedup) and the three-layer configuration dropped to 1.18 ms (1.34×). The same 124 MiB covers a larger share of the two-layer configuration's weights, which helps explain its bigger gain. When we marked 144 MiB, more than L2 can hold, the gain disappeared.

Huginn's shared weights occupy several gigabytes. Even if the entire 128 MiB cache held reusable weights on all 32 passes, Huginn could avoid at most about 4.3 GB of weight reads per token, roughly 4% of its weight traffic. The corresponding upper bound for Ouro-1.4B is about 5% of weight traffic. Those percentages bound the reads saved. The measured LoopFormer speedups came from a setting where L2 could cover a much larger share of the weights.

## 3. Decoding with Larger Batches

Each decode step reads the weights for the whole batch. A larger batch produces more tokens per step and spreads those reads across more tokens. But each additional request brings its own KV cache, which takes up memory and adds attention work. At long contexts, KV reads can take over as the main cost per step, and the space taken up by KV can limit how far batching goes.

We profiled a decode step with `nsys` at different batch sizes and context lengths. In the figure, the colors show the share of GPU kernel time and the number above each bar is the separately measured step time. Each configuration was profiled once, with a slightly shorter context than in the step timing run, so the shares are approximate. In deterministic mode, the decode implementation produces bit-identical outputs to the Hugging Face implementation.

![Decode step time by kernel type across model and batch configurations]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/time_split.png" | relative_url }})

Huginn spends most of its time in matrix multiplications even at batch 32 with a 512-token context. They account for 68% of GPU kernel time, while attention accounts for 29%. Ouro-1.4B has less weight traffic per step, so attention takes over sooner. It accounts for 78% at batch 128 with a 512-token context and 88% at batch 30 with a 4,000-token context.

Huginn's matrix multiplications take 67–72 ms, close to the 65–66 ms estimate for reading the weights across all loops at memory bandwidth. At batch 30 and context 4,000, Ouro's attention takes 59.1 ms, close to the 57.8 ms estimate for reading its KV. Moving fewer bytes is likely to help more than trying to move the same bytes faster.

At a 4,000-token context, Huginn fits at most eight requests on this GPU, for 63 tokens/s. Ouro-1.4B fits 30. Both limits come from the amount of KV stored per token.

![KV-cache storage per token across looped and standard transformers]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/kv_per_token.png" | relative_url }})

The decoding setup stores a KV pair for each layer pass. Ouro-1.4B runs its 24 layers four times and stores 96 pairs per token. Huginn stores 132 pairs for its 132 layer passes. Neither model uses grouped-query attention (GQA). Each KV pair is twice as wide for Ouro-1.4B as for Qwen3-1.7B, and more than five times as wide for Huginn as for Qwen3-4B. Ouro-1.4B therefore stores 6.9× as much KV per token as Qwen3-1.7B. Huginn stores 18.9× as much as Qwen3-4B.

Reducing KV storage could let Huginn batch more requests and spread its weight reads across more tokens. For Ouro-1.4B at long context, reducing KV reads would cut its largest cost per step.

## 4. Reducing KV Storage and Reads

We compared hidden states, keys, and values in two ways. First we compared the same layer on consecutive loops. Then we compared adjacent layers within the same loop. We measured relative change, ‖a − b‖ / ‖b‖, where smaller values mean the two representations are closer. The measurements cover prefill on 16 English book passages of 512 tokens each.

![Relative change in hidden states and KV across loops and layers]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/similarity.png" | relative_url }})

Huginn's keys change less from one loop to the next in later loops. The change is 52% from loop 1 to 2, 9% at loop 10, 2% at loop 18, and under 1% in the last few loops. Values and hidden states follow the same trend more slowly. From loop 17 on, keys change by less than 3% per loop and values by less than 5%. Ouro runs four loops, and its keys are still changing by 13% on the final loop, down from 40% on the second.

Across adjacent layers, keys and values have a relative change of 1.4–1.6 and near-zero cosine similarity. Hidden states are closer, with a relative change of 0.44–0.50. Qwen3-1.7B shows a similar pattern across layers. Since adjacent layers use different projections, these measurements address direct similarity. We did not test whether one layer's KV could be reconstructed from another's.

The strongest similarity we saw was between later passes through the same layer in Huginn. Those passes are a natural starting point for testing whether multiple loops can share a KV copy.

**Projected Throughput Gains**

Storing less KV makes room for a larger batch, so each weight read serves more tokens. Reading less KV directly reduces attention's memory traffic. A method can do either or both, so the model tracks the two effects separately.

Let <code>m_store</code> be the factor by which stored KV shrinks, and <code>m_read</code> be the factor by which KV reads per request shrink. At the memory limit, we approximate the maximum batch as the memory available for KV divided by the stored KV per request. Applying that to the per-token read model in Section 1 gives the throughput gain:

<p style="text-align: center"><strong>S = 1 ÷ (w ÷ m<sub>store</sub> + f ÷ m<sub>read</sub>)</strong></p>

Here w and f are the weight and KV shares of the bytes read at the original memory-limited batch. The formula assumes that bandwidth stays roughly constant, the freed memory can be used to increase the batch, and reads still dominate step time. Other traffic accounts for less than 1% at the two baseline points. The formula also leaves out the work of compressing KV or selecting which parts to read.

At a 4,000-token context, the weight and KV shares are 54% and 46% for Huginn at batch 8, and 10% and 90% for Ouro-1.4B at batch 30. The model is within 3% of measured throughput at those two baseline points. The figure and table below project what would happen under different KV reductions. They include whole-number batch sizes, the remaining traffic, and a compute limit. For larger batches we use two compute rates, about 150 TFLOP/s measured at batch 128 and 277 TFLOP/s measured in a sustained BF16 benchmark on the same card. We show a range where the results differ. Lighter bars mark cases beyond the batch sizes measured for the model.

![Modeled throughput gains from reducing KV storage and reads]({{ "/images/blogs/2026-12-01-optimizing-inference-for-looped-transformers/kv_gain.png" | relative_url }})

<div class="table-container" markdown="1">

| Method | m_store | m_read | Huginn gain | Batch needed | Ouro gain | Batch needed |
|---|---|---|---|---|---|---|
| Store KV in 8 bits | 2 | 2 | 2.0× | 16 | 2.0× | 60 |
| Store KV in 4 bits | 3.9 | 3.9 | 3.9× | 31 | 3.8× | 117 |
| Keep 50% of tokens | 2 | 2 | 2.0× | 16 | 2.0× | 60 |
| Keep 25% of tokens | 4 | 4 | 4.0× | 32 | 3.9–4.0× | 121 |
| Store all, read 25% per step | 1 | 4 | 1.5× | 8 | 3.1× | 30 |
| Store all, read 10% per step | 1 | 10 | 1.7× | 8 | 5.3× | 30 |
| Merge loops, one KV per layer | 16.5 / 4 | 1 | 2.0× | 134 | 1.1× | 121 |
| Merge loops + read 10% per step | 16.5 / 4 | 10 | 10.9–12.6× | 134 | 8.2–8.6× | 121 |

</div>

The 4-bit row includes one 16-bit scale per 128 values, giving about 3.9× compression. In the loop-merging rows, the storage factors are 16.5× for Huginn (132 pairs reduced to eight per token) and 4× for Ouro (96 reduced to 24). Each loop still reads the shared copy in the storage-only scenario, so the total read volume stays the same.

For Huginn, loop merging that only saves storage gives a projected 2.0× gain by making room for more requests. Reading just 10% of KV with the original batch gives 1.7×. For Ouro, reading just 10% gives a projected 5.3×, while storage-only merging gives 1.1×. Combining the two changes yields projections above 8× for both models. We did not implement these KV reductions or measure their effect on generation quality.

With shorter contexts, more requests fit from the start and the batch can reach the compute limit sooner. The gains then depend more on achieved compute throughput at large batches, so we leave short-context speedups unquantified.

## Summary

Weight reuse helps when L2 can hold a substantial share of the shared block. Batching amortizes weight reads, but the KV cache limits batch size and can dominate memory traffic at long contexts. Huginn's later loops are similar enough to make KV sharing worth testing. The throughput projections separate the benefit of storing less from the benefit of reading less. Measuring generation quality alongside throughput is the next step.


## References

[1] Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, arXiv:2502.05171, 2025.

[2] Zhu et al., *Scaling Latent Reasoning via Looped Language Models*, arXiv:2510.25741, 2025.

[3] Jeddi et al., *LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation*, ICLR 2026. [arXiv:2602.11451](https://arxiv.org/abs/2602.11451).
