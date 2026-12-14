# Fast ASR Architectures vs Autoregressive Whisper for Long-Form Hindi/Hinglish (M1 8 GB)

Scope note: Only peer-reviewed or arXiv papers are cited. Throughput numbers come from GPU benchmarks (mostly A100). I found no paper that benchmarks these models on Apple Silicon or M1 with 8 GB of RAM; see the Gaps sections. "RTFx" means inverse real-time factor (audio seconds processed per wall-clock second; higher is faster).

## Q1. CTC and RNN-T/TDT models (FastConformer, Parakeet, TDT): throughput vs Whisper

### Takeaway
Non-autoregressive CTC and TDT decoders on a FastConformer encoder are about 10–30x faster than Whisper large-v3 at comparable English WER. On the reproducible Open ASR Leaderboard, Parakeet-TDT-0.6B reaches about 3,300 RTFx against Whisper large-v3's 146. None of the published NVIDIA Parakeet or Canary checkpoints in these papers cover Hindi, so the architecture fits the task but the public weights do not.

### Cited Findings
- **Fast Conformer** (Rekesh, Koluguri, Kriman, Majumdar, Noroozi, Huang, Hrinchuk, Puvvada, Kumar, Balam, Ginsburg; ASRU 2023; arXiv:2305.05084): 8x downsampling Conformer redesign, **2.8x faster than the original Conformer**. Global attention is replaced with limited-context attention after training, and a global token is added in fine-tuning. This allows **transcription of up to 11 hours of audio in one pass**. — [arXiv:2305.05084](https://arxiv.org/abs/2305.05084)
- **Token-and-Duration Transducer (TDT)** (Xu, Jia, Majumdar, Huang, Watanabe, Ginsburg; 2023; arXiv:2304.06795): predicts a token and how many frames to skip. Reports **up to 2.82x faster inference than conventional RNN-T with better accuracy** on ASR, and 2.27x faster on speech translation. The abstract page gives no specific WER figures. — [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
- **Open ASR Leaderboard** (Srivastav, Zheng, Bezzam, Le Bihan, Koluguri, Żelasko, Majumdar, Moumen, Gandhi; arXiv:2510.06961, 2025, rev. Mar 2026): benchmarks 86 systems on an A100-80GB with batch size up to 64. It concludes that "CTC and TDT decoders offer superior RTFx," which makes them better suited to long-form and batched use. AED (Conformer + Transformer decoder) models give the best WER but are "significantly slower." Selected numbers (WER % / RTFx): — [arXiv:2510.06961](https://arxiv.org/html/2510.06961)

| Model | Decoder | EN short WER / RTFx | EN long-form WER / RTFx | Multilingual (de/fr/it/es/pt) WER / RTFx |
|---|---|---|---|---|
| FastConformer CTC Large | CTC | 8.96 / 6400 | – | – |
| Parakeet CTC 0.6B | CTC | – | 13.7 / 4383 | – |
| Parakeet CTC 1.1B | CTC | 7.40 / 2730 | 12.9 / 2790 | – |
| Parakeet TDT 0.6B v2 | TDT | 6.05 / 3390 | – | – |
| Parakeet TDT 0.6B v3 | TDT | 6.32 / 3330 | 10.7 / 1000 | 4.81 / 1720 |
| Canary 1B | AED | 6.50 / 235 | – | – |
| Canary 1B v2 | AED | 7.15 / 749 | – | 4.60 / 634 |
| Whisper large-v3 | AED (AR) | 7.44 / 146 | 11.2 / 68.6 | 4.81 / 111 |
| Whisper large-v3 turbo | AED (AR, 4-layer dec) | 7.83 / 200 | 11.0 / 148 | – |
| Distil-Whisper large-v3.5 | AED (AR, 2-layer dec) | 7.21 / 202 | 11.7 / 156 | – |
| CrisperWhisper | AED (AR) | 6.67 / 84.1 | – | – |

- On long-form English, Parakeet-TDT-0.6B-v3 is about **14.6x faster than Whisper large-v3** (1000 vs 68.6 RTFx) with lower WER (10.7 vs 11.2). Parakeet-CTC-1.1B is about **40x faster** (2790 RTFx) at a cost of about 1.7 WER points. — [arXiv:2510.06961](https://arxiv.org/html/2510.06961)
- The leaderboard's multilingual track covers only German, French, Italian, Spanish and Portuguese. **Hindi is not evaluated.** — [arXiv:2510.06961](https://arxiv.org/html/2510.06961)
- **Granary** (Koluguri et al., Interspeech 2025, arXiv:2505.13404) is the dataset behind NVIDIA's multilingual v3/v2 models. It covers **25 European languages**. — [arXiv:2505.13404](https://arxiv.org/abs/2505.13404)

### Inferences
- In the paper's numbers, the speed advantage comes from the decoder, not the encoder size. The 0.6B TDT model is more than 10x faster than the 1.55B Whisper large-v3, mainly because it needs no sequential token-by-token decoder passes. This advantage should carry over to an M1, where autoregressive decoding is the bottleneck. The size of the gain on Apple GPU/ANE is untested in the literature.
- A 0.6B FastConformer in fp16 is about 1.2 GB of weights, which is plausible within 8 GB (arithmetic from parameter count, not measured).
- Granary is European-only, so Parakeet v3 and Canary-1B-v2 probably lack Hindi. Hindi needs an Indic-trained FastConformer/Conformer (see Q2).

### Gaps
- No peer-reviewed RTFx numbers on Apple Silicon (MLX/CoreML) for any of these models.
- The TDT abstract gives no absolute WER numbers. Full tables were not extracted.
- No paper gives a Hindi or Hinglish WER for Parakeet or Canary.

## Q2. MMS, OWSM-CTC, Canary, Moonshine, SeamlessM4T, Indic models: speed, size, Hindi support, timestamps

### Takeaway
For Hindi, the strongest published evidence favors **Indic-specific Conformer models** (AI4Bharat IndicASR/IndicConformer). On the IndicVoices Hindi test set, IndicASR gets 15.0 WER against Whisper's 34.0 and MMS's 38.9. **MMS** (CTC, 1,107 languages) and **OWSM-CTC** (encoder-only CTC, 3–4x faster than OWSM's AED) are the open multilingual non-autoregressive options. **Moonshine** is English-focused, and the Canary/Parakeet European releases do not cover Hindi.

### Cited Findings
- **MMS: "Scaling Speech Technology to 1,000+ Languages"** (Pratap, Tjandra, Shi, Tomasello, Babu, Kundu, Elkahky, Ni, Vyas, Fazel-Zarandi, Baevski, Adi, Zhang, Hsu, Conneau, Auli; arXiv:2305.13516, 2023). wav2vec 2.0 pre-training covers 1,406 languages, ASR covers **1,107 languages**, and language ID covers 4,017. The ASR model "more than halves the WER of Whisper on 54 languages of FLEURS." — [arXiv:2305.13516](https://arxiv.org/abs/2305.13516)
- On **Hindi specifically**, MMS does poorly on in-domain Indian speech: **38.9 WER on IndicVoices Hindi**, against Whisper 34.0, Azure 27.2, USM 20.5 and **IndicASR 15.0**. — [IndicVoices, Javed et al., ACL Findings 2024, arXiv:2403.01926](https://arxiv.org/html/2403.01926v1)
- **IndicVoices / IndicASR** (Javed et al., ACL Findings 2024): a 7,348-hour dataset across 22 Indian languages. IndicASR is a multilingual Conformer of about **130M params** covering all 22 scheduled languages. The data deliberately includes code-mixed prompts, such as English banking terms in Indian-language speech. The decoder type (CTC vs RNN-T) is not stated in the paper. — [arXiv:2403.01926](https://arxiv.org/html/2403.01926v1); [ACL Anthology](https://aclanthology.org/2024.findings-acl.639.pdf)
- **Vistaar / IndicWhisper** (Bhogale, Sundaresan, Raman, Javed, Khapra, Kumar; Interspeech 2023; arXiv:2305.15386): 59 Indian-language benchmarks. IndicWhisper (Whisper fine-tuned on 10.7k hours, 12 languages) has the lowest WER on 39 of 59 benchmarks, with an average reduction of 4.1 WER. It is still autoregressive, so it does not solve the speed problem. — [arXiv:2305.15386](https://arxiv.org/abs/2305.15386)
- **OWSM-CTC** (Peng, Sudo, Shakeel, Watanabe; ACL 2024; arXiv:2402.12654): an encoder-only CTC speech foundation model trained on 180k hours of public data for ASR, speech translation and language ID. It is **"3 to 4 times faster for inference"** than encoder-decoder OWSM, and its **long-form ASR runs 20x faster** than the baseline with better results. — [arXiv:2402.12654](https://arxiv.org/abs/2402.12654)
- **Moonshine** (Jeffries, King, Kudlur, Nicholson, Wang, Warden; arXiv:2410.15608, 2024): Moonshine Tiny needs **about 5x less compute than Whisper tiny.en** for a 10 s segment, with no WER increase. It is benchmarked against English-only Whisper, so it is not a Hindi option. — [arXiv:2410.15608](https://arxiv.org/abs/2410.15608)
- **Canary** AED models are about 10x slower than TDT/CTC on the same hardware (Canary-1B: 235 RTFx; Canary-1B-v2: 749). Their multilingual training data (Granary) is European-only. — [arXiv:2510.06961](https://arxiv.org/html/2510.06961); [arXiv:2505.13404](https://arxiv.org/abs/2505.13404)
- A 2026 Hindi benchmark paper (Vaani Benchmark v1.0, arXiv:2606.21408) reports IndicConformer as robust to noise: a 3.7-point WER degradation from >25 dB to <5 dB SNR. It also reports the largest Lahaja-to-Vaani Hindi gap. — [arXiv:2606.21408](https://arxiv.org/pdf/2606.21408) (search-snippet level, full text not read)

### Inferences
- For a Hindi/Hinglish lecture pipeline, the best fit is an AI4Bharat IndicConformer-style CTC/RNN-T model. It combines non-autoregressive decoding, a small size (about 130M in the IndicVoices paper) and Indian in-domain training. MMS gives broad coverage but weak in-domain Hindi accuracy.
- Native-script Hindi output from Indic models will render English technical terms in Devanagari or in mixed form, depending on the transcription conventions (IndicVoices has verbatim vs standardized levels). Plan for normalization.

### Gaps
- **SeamlessM4T** (arXiv:2308.11596): not fetched. I have no verified speed or Hindi WER numbers to cite.
- Exact OWSM-CTC parameter count and language list were not on the abstract page. Verify from the full paper (believed to be about 1B params on OWSM v3.1 data, unverified).
- The **IndicConformer 600M** checkpoint numbers seen (for example 13.5 WER on Kathbath Hindi) come from Hugging Face model cards, not papers, so they are excluded.
- No 2023–2026 paper found that benchmarks a non-autoregressive model on **Hinglish (Hindi-English code-switched)** lecture speech. The code-switching literature found (MUCS 2021, HingCoS, 2019–2022) predates the target window. [arXiv:2104.00235](https://arxiv.org/pdf/2104.00235) describes the MUCS 2021 Hindi-English code-switching challenge data (about 90 h train).

## Q3. Parallel-decoding and faster Whisper variants; CTC forced alignment for timestamps (WhisperX)

### Takeaway
Whisper speed-ups that keep the autoregressive decoder give about 1.4–2x (turbo, distil, Medusa). Batched inference over VAD chunks (WhisperX) gives about 12x on GPU. None of these approaches CTC/TDT throughput. WhisperX also shows the standard hybrid: Whisper for text, then a wav2vec2 CTC forced aligner for word timestamps, at under about 10% extra cost.

### Cited Findings
- **WhisperX** (Bain, Huh, Han, Zisserman; Interspeech 2023; arXiv:2303.00747). VAD Cut & Merge (merge to ≤30 s) plus batched inference gives **11.8x speed over Whisper** with lower long-form WER (TED-LIUM 9.7 vs 10.5; Kincaid46 11.8 vs 12.5). It also reduces repetition and insertions (TED-LIUM insertion rate 6.7 vs 7.7). Batching *without* VAD chunking hurts WER because of boundary effects. — [arXiv:2303.00747](https://arxiv.org/html/2303.00747)
- WhisperX word timestamps come from **forced phoneme alignment with a wav2vec2 CTC model**, adding **<10% to inference time**. Words with phonemes outside the aligner's vocabulary get the nearest phoneme's timestamp. Multilingual use requires a language-specific aligner, and the authors could not evaluate non-English segmentation quantitatively. — [arXiv:2303.00747](https://arxiv.org/html/2303.00747)
- **Whisper in Medusa's Ear** (Segal-Feldman, Shamsian, Navon, Hetz, Keshet; arXiv:2409.15869, 2024): multi-head prediction of several tokens per step, **about 50% latency reduction** with "minimal impact" on WER. — [arXiv:2409.15869](https://arxiv.org/abs/2409.15869)
- Whisper large-v3-turbo (200 RTFx) and Distil-Whisper large-v3.5 (202) are only about 1.4x faster than large-v3 (146) on short-form and about 2.2x faster on long-form (148/156 vs 68.6) in the batched A100 setting. — [arXiv:2510.06961](https://arxiv.org/html/2510.06961)
- **NeMo Forced Aligner** (Rastorgueva, Lavrukhin, Ginsburg; Interspeech 2023): Viterbi forced alignment over **CTC model outputs**, giving token, word and segment timestamps for subtitle generation. It works with reference text or ASR output. — [ISCA archive PDF](https://www.isca-archive.org/interspeech_2023/rastorgueva23_interspeech.pdf)

### Inferences
- On an 8 GB M1, WhisperX-style batching may give a smaller speed-up than on an A100 because memory limits batch size. The batched gains in the paper are GPU-measured.
- A CTC model that both transcribes and aligns (for example IndicConformer + NFA-style Viterbi) avoids running two models, unlike Whisper + wav2vec2.

### Gaps
- I found no peer-reviewed fully non-autoregressive Whisper model (a CTC head on the Whisper encoder) with Hindi results in 2023–2026.
- Whisper-Medusa's evaluated languages and exact WERs were not on the abstract page.

## Q4. Long-form handling: chunking, buffered and streaming CTC

### Takeaway
Two approaches have published support. (a) Attention-limited encoders that take hours of audio in one pass (FastConformer: up to 11 h). (b) VAD-based chunking at about 30 s followed by batching (WhisperX), which beats naive fixed windows. Encoder-only CTC long-form (OWSM-CTC) also reports a 20x speed-up over its autoregressive counterpart.

### Cited Findings
- FastConformer with limited-context attention plus a global token transcribes **up to 11 hours** of audio. — [arXiv:2305.05084](https://arxiv.org/abs/2305.05084)
- OWSM-CTC improves long-form ASR with a **20x speed-up** over AED OWSM. — [arXiv:2402.12654](https://arxiv.org/abs/2402.12654)
- VAD Cut & Merge chunking (merge threshold 30 s) enables batching without WER loss. Naive batched chunking degrades WER. — [arXiv:2303.00747](https://arxiv.org/html/2303.00747)
- The Open ASR Leaderboard notes that models "may adopt different chunking strategies," which affects long-form quality. Its long-form track shows CTC/TDT keeping their RTFx lead (Parakeet-CTC-1.1B 2790, TDT-0.6B-v3 1000, Whisper-large-v3 68.6). — [arXiv:2510.06961](https://arxiv.org/html/2510.06961)

### Inferences
- On an 8 GB machine, full-context attention over a long lecture grows quadratically in memory. Use limited-context attention or chunked/buffered inference (VAD segments of about 20–30 s) for 1–3 h lectures.
- CTC has no autoregressive state, so chunks are independent. This avoids Whisper's long-form failure modes (hallucination and repetition that carry across windows), as also suggested by wav2vec2's lower duplicate counts in WhisperX Table 2.

### Gaps
- I did not retrieve a dedicated 2023–2026 paper on buffered or streaming CTC chunk-overlap strategies. NeMo's buffered inference is documented only in non-paper docs, so it is not cited.

## Q5. Timestamp accuracy: CTC/forced alignment vs Whisper native timestamps

### Takeaway
CTC forced alignment clearly beats Whisper's native word timestamps (WhisperX AMI recall 60.3 vs 52.1, precision 84.1 vs 78.9 at a 200 ms collar). It is still worse than classic HMM aligners (MFA) at tight tolerances: within 50 ms, about 75–82% for MMS/WhisperX vs 89% for MFA on TIMIT. For lecture subtitles (about 100–200 ms tolerance), CTC alignment is enough: over 94% of TIMIT word boundaries fall within 100 ms.

### Cited Findings
- WhisperX (wav2vec2 alignment) vs Whisper native timestamps, word segmentation P/R at a 200 ms collar: **AMI 84.1/60.3 vs 78.9/52.1; Switchboard 93.2/65.4 vs 85.4/62.8**. — [arXiv:2303.00747](https://arxiv.org/html/2303.00747)
- **Rousso, Cohen, Keshet, Chodroff, "Tradition or Innovation" (Interspeech 2024, arXiv:2406.19363)**, word-boundary accuracy on TIMIT (≤25 / ≤50 / ≤100 ms): **MFA 72.8/89.4/97.4; WhisperX 52.7/82.4/94.2; MMS 43.5/75.7/94.7**. On Buckeye (all words, ≤50/≤100 ms): MFA 84.9/91.8, MMS 75.0/87.9, WhisperX 67.4/77.4. Median word-boundary shift on TIMIT: MFA 12.5 ms, WhisperX 23.5 ms, MMS 29.3 ms. WhisperX has catastrophic outliers on Buckeye (mean shift 11.7 s vs a 30 ms median), while MMS is more robust (mean 208 ms). These figures use only correctly recognized words. — [arXiv:2406.19363](https://arxiv.org/html/2406.19363)
- NFA (CTC Viterbi) produces non-overlapping word alignments and is argued to be well suited to word-by-word subtitles. — [Rastorgueva et al., Interspeech 2023](https://www.isca-archive.org/interspeech_2023/rastorgueva23_interspeech.pdf)

### Inferences
- For Hinglish, the aligner must cover both Devanagari and Latin-script tokens. An English-only wav2vec2 phoneme aligner (WhisperX default) would fall back to the nearest phoneme for Hindi words. A multilingual CTC aligner (MMS) or the Indic CTC model's own outputs are the safer choice.
- Expect a median boundary error of about 20–30 ms with occasional large outliers. Add a sanity check, such as clamping segment drift or re-aligning per VAD segment.

### Gaps
- No paper found that measures timestamp accuracy on Hindi or Hinglish speech.
- No paper quantifies CTC "peaky" spike timing bias for TDT/RNN-T timestamps vs CTC.
