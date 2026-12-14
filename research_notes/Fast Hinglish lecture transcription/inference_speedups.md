# Reducing Whisper-class ASR inference latency for long-form audio (applicability to M1 8 GB, mlx-whisper large-v3-turbo, single stream)

Scope note: only arXiv / peer-reviewed papers are cited. Numbers are as reported by authors on their hardware (mostly NVIDIA GPUs or x86 CPUs). None of the cited papers benchmark on Apple Silicon / MLX; all M1 statements are labelled as inferences.

## Q1. VAD segmentation + batched inference (WhisperX) — and why batching does not help on our M1

### Takeaway
WhisperX's 12x speedup comes from replacing Whisper's sequential, context-conditioned 30 s window loop with VAD-cut independent segments that can be batched; on a single M1 GPU running turbo (where the 32-layer encoder dominates and is compute-bound) batching cannot add throughput, but VAD segmentation is still worth keeping for hallucination/repetition control and for skipping silence.

### Cited Findings
- WhisperX (Bain, Huh, Han, Zisserman; INTERSPEECH 2023; arXiv:2303.00747) "enables a twelve-fold transcription speedup via batched inference"; adds VAD "Cut & Merge" pre-segmentation plus forced phoneme alignment for word timestamps — [WhisperX, arXiv:2303.00747](https://arxiv.org/abs/2303.00747)
- WhisperX states buffered/sliding-window long-form Whisper is prone to drifting, hallucination and repetition, and that the sequential (previous-text-conditioned) design blocks batching; VAD pre-segmentation improves transcription quality — [WhisperX](https://arxiv.org/abs/2303.00747)
- Distil-Whisper (arXiv:2311.00430) measures the same effect from the other side: OpenAI's sequential long-form algorithm vs a chunked (parallelisable) algorithm gives large-v2 a 9.9x speedup, but average OOD long-form WER rises 10.4 -> 11.7 (+1.3 abs) — [Distil-Whisper, arXiv:2311.00430](https://arxiv.org/html/2311.00430v1)
- Early Attentive Sparsification (arXiv:2506.15912) reports whisper-large-v3-turbo as the model with the largest gain from *encoder* token pruning (1.60x end-to-end at batch 1 on A100), which is only possible because turbo's runtime is encoder-dominated — [arXiv:2506.15912](https://arxiv.org/html/2506.15912v1)

### Inferences
- Why batch 1/4/8 = same throughput on M1: batching amortises *weight reads* across sequences, which helps only memory-bandwidth-bound phases (autoregressive decoding). The Whisper encoder processes 1500 audio frames per 30 s window in one pass — already a large matrix-multiply that saturates the GPU's FLOPs at batch 1. Turbo cut the decoder from 32 to 4 layers, so the encoder is the bulk of wall-clock time; batching a compute-bound stage just multiplies time linearly. (Back-of-envelope, not from a paper: encoder ~0.63 B params x 1500 frames x 2 FLOP ~ 1.9 TFLOP per window vs an M1 8-core GPU of ~2.6 TFLOPS fp32 => roughly 0.7-1 s/window compute floor; the 4-layer decoder (+ embedding) is ~170 M params ~ 0.35 GB fp16, ~5 ms/token at M1's ~68 GB/s.) The M1 numbers here are vendor specs / my arithmetic, not from a cited paper.
- Additional M1-specific reason: 8 GB unified memory is shared with the OS; batch 8 multiplies encoder activations and KV/cross-attn caches, risking memory pressure/swap that cancels any gain.
- Keep from WhisperX: VAD cut & merge (skip silence = fewer windows to encode; independent segments = no cross-window error propagation). Drop: batching.

### Gaps
- No paper found that measures Whisper batch scaling on Apple Silicon / MLX. The encoder-vs-decoder time split on M1 for turbo should be profiled locally to confirm the compute-bound hypothesis.
- WhisperX's 12x figure is on a large NVIDIA GPU with large-v2 (32-layer decoder), where decoding dominated; it does not transfer to turbo.

## Q2. Knowledge distillation (Distil-Whisper), large-v3-turbo's decoder reduction, chunked long-form

### Takeaway
Distil-Whisper showed that keeping the full encoder and shrinking the decoder to 2 layers gives 5.8x speed within ~1% WER and fewer long-form hallucinations; large-v3-turbo applies the same "deep encoder, shallow decoder" idea (4 decoder layers) — so on turbo, further decoder-side tricks have limited headroom and the encoder becomes the bottleneck.

### Cited Findings
- Distil-Whisper (Gandhi, von Platen, Rush; arXiv:2311.00430, 2023): "5.8 times faster with 51% fewer parameters while performing to within 1% WER on out-of-distribution test data"; "less prone to hallucination errors on long-form audio" — [arXiv:2311.00430](https://arxiv.org/abs/2311.00430)
- Architecture: encoder copied in full and frozen; decoder reduced to 2 layers (initialised from teacher's first and last). Latency rises with number of decoder layers (Table 12) — [Distil-Whisper HTML](https://arxiv.org/html/2311.00430v1)
- Long-form hallucination: repeated 5-gram duplicates 18,503 (distil-large-v2) vs 23,792 (large-v2), ~1.3x fewer; insertion error rate 2.1% vs 3.3% — [Distil-Whisper HTML](https://arxiv.org/html/2311.00430v1)
- Chunked long-form: chunked large-v2 is 9.9x faster than sequential (WER 10.4 -> 11.7); distil-large-v2 + chunking is 57.5x faster than sequential large-v2 at 11.6 WER — [Distil-Whisper HTML](https://arxiv.org/html/2311.00430v1)
- Relative 5.8x speedup was the same at batch 1 (short-form) and batch 16 (long-form) — [Distil-Whisper HTML](https://arxiv.org/html/2311.00430v1)
- Distil-Whisper large-v3 is English-only (noted by Hitachi authors as the reason they used turbo as a draft instead) — [Token Map Drafting, arXiv:2507.21522](https://arxiv.org/html/2507.21522v1)

### Inferences
- Distil-Whisper checkpoints are English-only, so they are not usable for Hinglish; turbo is the multilingual analogue.
- Since turbo already applied decoder shrinking, a further distilled turbo would gain little on M1 because the unchanged 32-layer encoder dominates (Amdahl's law). Encoder-side reductions (Q5) are the remaining lever.

### Gaps
- OpenAI released large-v3-turbo (32-layer encoder, 4-layer decoder, fine-tuned from large-v3) without a paper; I found no peer-reviewed/arXiv source from OpenAI describing its training. Its architecture is only indirectly confirmed by third-party papers that benchmark it (e.g. arXiv:2506.15912, 2603.06193).
- Chunk length/stride for the Distil-Whisper chunked algorithm was not extracted (I read only part of the paper).

## Q3. Speculative decoding / multi-token prediction at batch size 1

### Takeaway
Speculative decoding is lossless and targets exactly the batch-1 memory-bound decode loop, with 1.3-3x reported speedups on Whisper; but on turbo its ceiling is limited because the decoder is already small (a turbo draft for large-v3 yielded only 1.02-1.27x on CPU), and the gain applies only to the decoder share of runtime. A draft model also costs scarce RAM on an 8 GB M1; model-free (n-gram/token-map) or tiny acoustically-conditioned drafters are the more fitting variants.

### Cited Findings
- Distil-Whisper as assistant to large-v2: 2.0x faster at batch 1, "mathematically ensuring the same outputs"; distil-medium.en for medium.en: 2.4x — [Distil-Whisper](https://arxiv.org/html/2311.00430v1)
- Underlying algorithm: Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023 — [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- Model-free Token Map Drafting (Ho, Kokubo, Yamamoto, Kawaguchi — Hitachi; arXiv:2507.21522, 2025): precomputed n-gram token map as draft; speedup 1.27x (CI-AVSR) / 1.37x (internal) for large-v3; 1.12-1.36x for medium/small. Baseline large-v3 with **large-v3-turbo as draft** gave only 1.02x (CI-AVSR) / 1.27x (internal). Intel Core i5 laptop CPU, CTranslate2. Claims no accuracy degradation but reports no WER values. Argues running an extra draft model on-device adds overhead — [arXiv:2507.21522](https://arxiv.org/html/2507.21522v1)
- Whisper-Medusa (Segal-Feldman, Shamsian, et al., aiOla; arXiv:2409.15869; ICASSP 2025): extra prediction heads on frozen Whisper large-v2. LibriSpeech: Medusa-Linear 1.49x (test-clean, WER 4.00 -> 4.11) / 1.40x (test-other, WER 6.19 -> 8.07); Medusa-Block 1.37x (WER 3.40) / 1.29x (6.16). VoxPopuli fully supervised: Linear 1.31-1.48x but WER +1.5 to +6.3 abs; Block 1.23-1.40x, WER within ~±0.3. Measured on A10G at batch 8-16. Abstract's "50% latency reduction" is not matched by its own tables (best 1.49x) — [arXiv:2409.15869](https://arxiv.org/html/2409.15869v1)
- Whisper-Flash (Zhou et al.; arXiv:2609.32869, Sep 2026): two-layer drafter conditioned on audio; 3.16x / 2.85x audio-per-second vs greedy on LibriSpeech test sets, identical outputs to greedy, still faster at batch up to 96 and under temperature sampling; ablations say direct audio access matters most. Hardware/WER not visible in abstract — [arXiv:2609.32869](https://arxiv.org/abs/2609.32869)
- EAGLE-style speculative decoding for ASR (Zhang, Yue, Chen, Lu, Wei, Li; arXiv:2610.13506, Oct 2026): lossless, up to 1.9x on Whisper AED models, 2.4x on Conformer AED — [arXiv:2610.13506](https://arxiv.org/abs/2610.13506)
- Drax (arXiv:2510.04162): discrete flow-matching ASR used as draft for Whisper; reports substantial speedups over Whisper-Turbo as target, especially non-English (figures not extracted) — [arXiv:2510.04162](https://arxiv.org/pdf/2510.04162)
- SpecASR (arXiv:2507.18181) reports 3.04-3.79x but for LLM-based ASR, not Whisper — [arXiv:2507.18181](https://arxiv.org/html/2507.18181v1)

### Inferences
- On M1 batch-1, the decoder loop is bandwidth-bound, so speculative verification of k tokens costs ~one weight read — the right regime. But end-to-end gain = decoder share only; if the encoder is ~half or more of turbo's runtime on M1, a 2x decoder speedup yields <=1.3x overall.
- Hinglish/code-mixed lecture text has lower n-gram predictability than English read speech, so acceptance rates (and token-map / Medusa gains) will likely be lower than LibriSpeech figures; Medusa heads were trained on English LibriSpeech/VoxPopuli and would need retraining.
- Draft-model SD needs a second model resident in 8 GB; prefer model-free (token map / prompt-lookup) drafting, which costs ~no memory.
- None of these are available in mlx-whisper out of the box (implementation gap, not a research gap).

### Gaps
- No paper measures Whisper speculative decoding on Apple Silicon / MLX.
- No published turbo-as-target speculative results with a numeric WER table besides Drax (numbers not extracted) and Whisper-Flash (target model not confirmed from abstract).

## Q4. Quantization and pruning (int8/int4), effect on bandwidth-bound decode

### Takeaway
Weight-only int8/int4 quantization mostly shrinks memory (45-70%) with small WER cost (typically <0.3 abs on clean, up to ~+2 on noisy), but speed gains are inconsistent (sometimes slower) because dequantisation overhead hits compute-bound stages; on M1 it mainly helps the bandwidth-bound decoder and RAM headroom, not the encoder.

### Cited Findings
- "Quantization for OpenAI's Whisper Models: A Comparative Analysis" (Andreyev; arXiv:2503.09905, 2025): abstract claims latency -19%, size -45%, accuracy preserved. Table III (whisper.cpp *base*, 10 LibriSpeech files, CPU): baseline 141 MB / 10.64 s; INT8 78 MB / 9.02 s (WER unchanged 1.99%); INT5 53 MB / 11.11 s (slower); INT4 44 MB / 10.55 s. Small sample; headline numbers don't exactly match table; hardware description inconsistent — [arXiv:2503.09905](https://arxiv.org/html/2503.09905v1)
- "Quantizing Whisper-small: How design choices affect ASR performance" (Söhler, Irigoyen, Kirkedal; arXiv:2511.08093, 2025), fp32 baseline WER 3.48/11.88 (LibriSpeech clean/other): PyTorch int8 dynamic CPU +0.24/+1.79 WER, RTF 0.121 -> 0.077, size -57%; HQQ int4 CPU +0.04/+2.21, RTF *worse* 0.155; BNB nf4 GPU +0.06/+1.61, RTF 0.006 -> 0.008 (slower); Quanto int8 GPU -0.07/-1.23, slower; static int8 CPU +2.47/+4.04. Slowdowns attributed to LayerNorm/Softmax lacking low-bit kernels causing repeated dequantisation — [arXiv:2511.08093](https://arxiv.org/html/2511.08093v1)
- LiteASR (Kamahori, Kasai, Kojima, Kasikci; EMNLP 2025; arXiv:2502.20583): PCA-based low-rank approximation of encoder linear layers and reduced-dimension self-attention; compresses large-v3 encoder >50% (v2), matching Whisper-medium size with better accuracy; v1 reported ~40% encoder reduction and ~1.4x speedup with negligible accuracy loss — [arXiv:2502.20583](https://arxiv.org/abs/2502.20583); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.169/)
- "Six Layers Less: Encoder Pruning for Whisper with Label-Free Recovery" (arXiv:2609.27980, 2026) prunes encoder layers and reports speedups (numbers not extracted) — [arXiv:2609.27980](https://arxiv.org/pdf/2609.27980)

### Inferences
- On M1 8 GB: turbo fp16 is ~1.6 GB; 4-bit weights would cut it to ~0.5 GB, freeing RAM (less swap risk) and cutting decoder weight traffic per token ~3-4x. The encoder is compute-bound, so int4 weights do not reduce its FLOPs and dequant may add cost — expect modest end-to-end gain, consistent with the mixed speed results above. Measure WER on Hinglish before adopting; WER penalties were larger on noisy (test-other) data.
- LiteASR-style encoder low-rank compression directly targets the M1 bottleneck (encoder FLOPs) and is the most promising "compression" lever for turbo; check whether lite-whisper turbo checkpoints can be converted to MLX.

### Gaps
- No paper evaluates quantized turbo on Apple Silicon/MLX, or on code-mixed Hindi-English.
- None of the quantization papers analyse memory-bandwidth effects explicitly.

## Q5. Early exit, token pruning, encoder caching, multi-token prediction, faster attention

### Takeaway
Encoder token reduction is the best-evidenced lever for turbo: 1.6x end-to-end at batch 1 with +0.8 abs WER (English) by pruning 60% of encoder tokens after layer 2; train-free variants exist. Early exit for Whisper's decoder is essentially unexplored.

### Cited Findings
- Early Attentive Sparsification (Xu, Sharify, Mostafa, Webb, Yazar, Wang — d-Matrix; arXiv:2506.15912, 2025): prune encoder tokens by self-attention scores early in the encoder; A100, fp32, **batch 1**. large-v3-turbo: sparsify after layer 2 at 60% -> 1.601x, WER 1.67 -> 2.49 (+0.82); large-v3 (layer 3, 70%) 1.237x, +0.73; distil-large-v3 1.600x, +0.35. Gains reported to persist alongside other orthogonal optimisations — [arXiv:2506.15912](https://arxiv.org/html/2506.15912v1)
- Token merging for multilingual ASR (arXiv:2609.13151, 2026): ~1.27x encoder speedup at 0.40 reduction ratio (94 -> 74 ms) (from search snippet; not verified in full text) — [arXiv:2609.13151](https://arxiv.org/pdf/2609.13151)
- Stride-k subsampling (arXiv:2608.30927, 2026): train-free; stride-2 compound cuts audio tokens 75% and total GFLOPs ~52-58%, WER "largely retained on most benchmarks" (snippet only) — [arXiv:2608.30927](https://arxiv.org/pdf/2608.30927)
- Distil-Whisper notes effective early-exit schemes for seq2seq ASR remain future work — [Distil-Whisper](https://arxiv.org/pdf/2311.00430)
- Multi-token prediction: Whisper-Medusa (see Q3) — [arXiv:2409.15869](https://arxiv.org/html/2409.15869v1)

### Inferences
- Token pruning on turbo is the single highest-leverage research technique for an encoder-bound M1, but WER cost on accented/code-mixed speech is unknown and could exceed +0.8 abs; requires custom MLX code.
- Encoder caching: for non-overlapping VAD segments there is nothing to cache across windows; skipping silent audio via VAD is the practical "encoder cache".
- Faster attention (fused/flash kernels) matters less than expected: with 1500 frames the encoder is MLP/linear-dominated; no Whisper-specific paper with M1 numbers found.

### Gaps
- No peer-reviewed paper found on early exit for the Whisper decoder, or on flash-attention speedups for Whisper specifically.
- Token merging / stride-k / Six Layers Less numbers come from search snippets, not full-text reading.

## Q6. Hallucination / repetition loops in long-form Whisper and mitigations

### Takeaway
Hallucinations concentrate in non-speech/pauses and propagate through previous-text conditioning; turbo is markedly *less* loop-prone than large-v3 in long-form, and the cheapest mitigations are VAD gating + not conditioning on previous text; head-level fine-tuning (Calm-Whisper) and contrastive decoding (Whisper-CD) give large further reductions at some cost.

### Cited Findings
- Careless Whisper (Koenecke, Choi, Mei, Schellmann, Sloane; ACM FAccT 2024, DOI 10.1145/3630106.3658996; arXiv:2402.08021): "roughly 1% of audio transcriptions contained entire hallucinated phrases or sentences" not present in audio; hallucinations "disproportionately occur for individuals who speak with longer shares of non-vocal durations" — [arXiv:2402.08021](https://arxiv.org/abs/2402.08021)
- WhisperX: VAD Cut & Merge reduces drifting/hallucination/repetition of sliding-window long-form Whisper — [arXiv:2303.00747](https://arxiv.org/abs/2303.00747)
- Distil-Whisper: 1.3x fewer repeated 5-grams and IER 2.1% vs 3.3% vs large-v2 on long-form — [arXiv:2311.00430](https://arxiv.org/html/2311.00430v1)
- Calm-Whisper (Interspeech 2025; arXiv:2505.12969): identify hallucination-prone decoder heads in large-v3 by masking, fine-tune only those on non-speech with blank labels; >80% fewer non-speech hallucinations, <0.1% WER degradation on LibriSpeech — [arXiv:2505.12969](https://arxiv.org/abs/2505.12969v1); [ISCA Archive](https://www.isca-archive.org/interspeech_2025/wang25b_interspeech.html)
- Whisper-CD (Sungkyunkwan Univ.; arXiv:2603.06193, 2026): training-free multi-negative contrastive decoding targeting silence hallucination, cross-segment repetition loops and content skips. Long-form WER baselines: large-v3 loops so badly WER >100% (Earnings22 520.9%, CORAAL 208.8%) vs turbo 33.3% / 38.8%. With CD, turbo: CORAAL 38.75 -> 14.43, Earnings22 33.25 -> 16.16, TED-LIUM 12.93 -> 10.11, REV-16 19.82 -> 14.81, VoxPopuli 30.63 -> 25.71. Cost on turbo: 168.9 -> 144.2 tok/s, RTF 0.0239 -> 0.0346 (~45% slower); for large-v3 RTF *improved* 0.289 -> 0.166 because loops were removed. CD is ~48% faster than beam-5 on turbo with lower WER on CORAAL/TED-LIUM — [arXiv:2603.06193](https://arxiv.org/html/2603.06193v1)
- Mechanistic interpretability of ASR (arXiv:2508.15882): a single cross-attention head (layer 18, head 13) strongly influences repetition; targeting it alone reduced repetition 78.1% (snippet; model per paper) — [arXiv:2508.15882](https://arxiv.org/pdf/2508.15882)
- SAE/representation steering for hallucination (arXiv:2606.07473, 2026), evaluated on Whisper small and large-v3, compared against Calm-Whisper — [arXiv:2606.07473](https://arxiv.org/pdf/2606.07473)

### Inferences
- For our loops: (1) VAD-gate so silent/music stretches never reach the decoder; (2) disable conditioning on previous text (stops error propagation, consistent with WhisperX/Whisper-CD diagnoses); (3) keep temperature fallback / compression-ratio checks; (4) if still looping, Whisper-CD is training-free but costs ~45% RTF on turbo — only worth it where loops occur (e.g. re-decode flagged segments only). Repetition loops also waste decode time, so removing them is itself a speedup (Whisper-CD large-v3 result).

### Gaps
- No hallucination study specifically on Hindi/Hinglish or lecture audio found.
- Careless Whisper's harm-category percentages were not verified in this pass.

## Q7. Streaming / chunked inference

### Takeaway
Whisper-Streaming achieves ~3.3 s latency via re-decoding a growing buffer with a local-agreement policy — it optimises *latency to first words*, not total throughput, and re-encodes audio repeatedly, so it is the wrong tool for offline batch transcription of recorded lectures.

### Cited Findings
- Whisper-Streaming (Macháček, Dabre, Bojar; IJCNLP-AACL 2023 demo; arXiv:2307.14743): "local agreement policy with self-adaptive latency"; 3.3 s latency on unsegmented long-form speech — [arXiv:2307.14743](https://arxiv.org/abs/2307.14743)
- Chunked (parallel) vs sequential long-form trade-off: 9.9x faster, +1.3 WER abs (large-v2) — [Distil-Whisper](https://arxiv.org/html/2311.00430v1)

### Inferences
- For offline YouTube lectures: use VAD-chunked independent segments (WhisperX-style) processed sequentially at batch 1; skip streaming policies (they increase total compute through repeated re-encoding of overlapping buffers).

### Gaps
- No WER figure found in the Whisper-Streaming abstract; full paper not read.

## Overall applicability ranking for M1 8 GB, mlx-whisper turbo, single stream (inference, not from any one paper)
1. VAD gating + no previous-text conditioning: cuts encoded audio (silence) and loops; near-zero WER cost; highest priority (WhisperX, Careless Whisper, Whisper-CD).
2. 4-bit/8-bit weights: frees RAM and speeds decoder; small WER risk; verify on Hinglish (arXiv:2511.08093, 2503.09905).
3. Encoder token pruning / low-rank encoder (arXiv:2506.15912, LiteASR): targets the actual M1 bottleneck (1.4-1.6x), needs custom code and WER validation.
4. Speculative / multi-token decoding: lossless but bounded by the small turbo decoder's share of runtime; prefer model-free drafting for RAM (arXiv:2507.21522, 2610.13506, 2609.32869).
5. Batching: no benefit on this hardware (compute-bound encoder) — consistent with the user's measurement.
6. Distil-Whisper: English-only; not applicable to Hinglish.
