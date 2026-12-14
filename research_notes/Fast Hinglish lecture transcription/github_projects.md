# GitHub / Hugging Face projects for fast Hinglish lecture transcription on M1 8 GB

Method: repo metadata (stars, last push, license, archived flag) pulled straight from the GitHub REST API (`gh api repos/...`) and the Hugging Face model API on 2026-12-12. "Last push" is `pushed_at`, so it counts pushes to any branch. Speed and WER figures are each project's **own** claims, quoted from its README or model card. None were reproduced. No code was installed or run.

Note on renamed repos: `argmaxinc/WhisperKit` now redirects to **argmaxinc/argmax-oss-swift**, and `Blaizzy/mlx-audio` redirects to **Neywa-Labs/mlx-audio**. `mlx-community/mlx-whisper` and `AI4Bharat/IndicWhisper` do not exist as GitHub repos: mlx-whisper lives in ml-explore/mlx-examples, and IndicWhisper lives in AI4Bharat/vistaar.

## Ranked shortlist (most reusable first)

| # | Project | Stars / last push / license | Apple Silicon | Hindi / Hinglish | Timestamps | Reuse note |
|---|---|---|---|---|---|---|
| 1 | Oriserve/Whisper-Hindi2Hinglish-Apex (HF) + knownsense/whisper-hindi-apex-mlx (HF MLX conversion) | 4,631 dl / 2025-10-29 / Apache-2.0; MLX conv: 51 dl, 2026-03-27, Apache-2.0 | Yes. The MLX weights load straight into `mlx_whisper.transcribe` | Hinglish fine-tune, output in Roman script | Whisper segment timestamps (not verified after fine-tune) | Drop-in model swap for the current pipeline: same large-v3-turbo architecture, so speed should be about the same |
| 2 | ggml-org/whisper.cpp | 56,108 / 2026-12-11 / MIT | Metal GPU + Core ML (ANE) encoder; built-in Silero VAD | Multilingual Whisper; any HF fine-tune can be converted | Segment timestamps; word-level marked "experimental" (`-ml 1`) | Lowest-RAM option; replaces the ffmpeg-silencedetect chunker with `--vad` |
| 3 | Neywa-Labs/mlx-audio | 8,431 / 2026-12-12 / MIT | MLX native | Whisper (99 languages) and MMS (1000+); Parakeet/Canary have no Hindi | Depends on the model | Single MLX API to try other ASR models later |
| 4 | m-bain/whisperX | 26,718 / 2026-11-21 / BSD-2 | CPU only on Mac (faster-whisper backend) | Whisper Hindi; needs a Hindi wav2vec2 aligner | wav2vec2 forced-alignment word timestamps | Reuse the alignment and VAD-batching ideas, not the runtime |
| 5 | Trelis/whisper-hinglish-preview (HF) | 1,112 dl / 2026-06-18 / Apache-2.0 | Needs MLX conversion (`convert.py`) | Best published Hinglish WER found; output in mixed script | Card prompts with `<|notimestamps|>` (risk for timestamps) | Accuracy candidate; test timestamp quality before adopting |
| 6 | snakers4/silero-vad | 10,880 / 2026-11-26 / MIT | CPU/ONNX; under 1 ms per 30 ms chunk | Language-agnostic (6000+ languages) | Speech start/end | Replace silencedetect for smarter cut points |
| 7 | argmaxinc/argmax-oss-swift (WhisperKit) | 6,492 / 2026-12-12 / MIT | Core ML / ANE, Swift | Whisper multilingual | Word and segment | Pattern for VAD chunking; Swift-only, so not a direct fit |
| 8 | AI4Bharat IndicConformer (repo + HF 600M multilingual) | 112 / 2025-06-20 / MIT; HF: 200,608 dl, gated | ONNX on HF; Core ML community port (harikanth, 504 dl) | Hindi, Devanagari | CTC/RNNT (no Whisper-style segments) | Alternative Hindi engine; untested on M1 |
| 9 | Dicklesworthstone/bulk_transcribe_youtube_videos_from_playlist | 700 / 2025-02-27 / no license field | CUDA-oriented (faster-whisper) | Whisper | Segment + confidence metadata | Playlist / metadata structure only |
| 10 | mustafaaljadery/lightning-whisper-mlx | 958 / 2024-05-08 (stale) / no license | MLX | Whisper | Segment only (word-timestamp request is an open issue) | Its batched-decode idea; batching already gave us no gain |

## Apple Silicon Whisper runtimes: which is fastest on M1 per their own benchmarks?

### Takeaway
None of the runtimes publishes a like-for-like M1 8 GB benchmark of large-v3-turbo on long-form multilingual audio. The headline speed claims come from other hardware (A100 for insanely-fast-whisper, M2 for Lightning-SimulWhisper and TheWhisper) or compare against weak baselines. whisper.cpp with the Core ML encoder and the MLX runtimes are the credible M1 options. Our measured 4.5x realtime per window is probably near the M1 ceiling for turbo.

### Cited Findings
- **ml-explore/mlx-examples** (whisper; source of `mlx_whisper`): 9,104 stars, last push 2026-04-06, MIT. Supports `word_timestamps=True`, `convert.py` for any PyTorch/HF checkpoint, and `-q` 4-bit quantization. Its README documents no batched decoding. — [repo](https://github.com/ml-explore/mlx-examples/tree/main/whisper)
- **lightning-whisper-mlx**: 958 stars, last push 2024-05-08, no license detected. Claims "10x faster than Whisper CPP, 4x faster than current MLX Whisper implementation" through batched decoding (default batch_size 12), distilled and quantized models. Its model list predates turbo; open issues include "Add support for new turbo model", "Word level timestamps", "Specify a different language for transcription" and hallucination reports. — [repo](https://github.com/mustafaaljadery/lightning-whisper-mlx), [issues](https://github.com/mustafaaljadery/lightning-whisper-mlx/issues)
- **whisper.cpp**: 56,108 stars, last push 2026-12-11, MIT. "On Apple Silicon, the inference runs fully on the GPU via Metal". The Core ML encoder on the ANE gives "more than x3 faster compared with CPU-only execution". The README now also cites an ANEForge encoder said to be "about 2x faster than the Core ML encoder from tiny to medium". It has built-in Silero VAD (`--vad`, ggml-silero-v6.2.0, 864 KB) and word timestamps via `-ml 1`, flagged experimental. — [repo](https://github.com/ggml-org/whisper.cpp)
- **WhisperKit (argmax-oss-swift)**: 6,492 stars, last push 2026-12-12, MIT. Core ML/ANE, Swift. Has a VAD chunking strategy (`chunkingStrategy: .vad`) that "splits the audio at silence (VAD) boundaries, so the result matches a full-file transcription run … only peak memory differs". Word and segment timestamps. Model conversion tooling: argmaxinc/whisperkittools (252 stars, last push 2026-03-25). — [repo](https://github.com/argmaxinc/argmax-oss-swift), [whisperkittools](https://github.com/argmaxinc/whisperkittools)
- **insanely-fast-whisper**: 13,055 stars, last push 2025-10-25, Apache-2.0. Its "150 min in ~98 s" headline is large-v3 with fp16, batch 24 and Flash Attention 2, measured on an NVIDIA GPU (the table compares against faster-whisper on GPU). On Mac it runs through `--device-id mps`, and the README publishes no Mac numbers. — [repo](https://github.com/Vaibhavs10/insanely-fast-whisper)
- **FluidAudio**: 3,403 stars, last push 2026-12-12, Apache-2.0. Swift, Core ML on the ANE ("avoiding GPU/MPS entirely"). Its ASR is Parakeet TDT v3, which covers "25 European languages and Japanese". The README lists no Hindi ASR (Hindi appears only for Kokoro TTS). It also offers Silero VAD and diarization. — [repo](https://github.com/FluidInference/FluidAudio)
- **mlx-audio (Neywa-Labs)**: 8,431 stars, last push 2026-12-12, MIT. Its STT models include Whisper (99+ languages, `mlx-community/whisper-large-v3-turbo-asr-fp16`), MMS (1000+ languages), VibeVoice-ASR (timestamps, diarization, "50+ long-form" languages), Voxtral, Qwen3-ASR and Nemotron 3.5 ASR (40 locales). Parakeet, Canary and Cohere Transcribe have no Hindi. — [repo](https://github.com/Neywa-Labs/mlx-audio)
- **parakeet-mlx**: 1,008 stars, last push 2026-12-11, Apache-2.0. Default model is parakeet-tdt-0.6b-v3, listed as 25 European languages (no Hindi). Has word-level timestamps, 120 s default chunking with overlap, and local attention to cut memory on long audio. — [repo](https://github.com/senstella/parakeet-mlx), [mlx-audio table](https://github.com/Neywa-Labs/mlx-audio)
- **Lightning-SimulWhisper**: 694 stars, last push 2026-02-09. MLX decoder plus Core ML encoder; claims "15x speedup on encoding, 18x speedup on decoding" versus PyTorch. The author runs large-v3-turbo in real time on an M2 MacBook Pro and says "the MLX-only version consumes way too much power, so using the CoreML encoder is recommended". — [repo](https://github.com/altalt-org/Lightning-SimulWhisper)
- **TheStageAI/TheWhisper**: 916 stars, last push 2026-12-11. ANE runtime with "~2W power consumption, ~575 MB RAM usage, no PyTorch/MLX needed"; its benchmark chart is for an M2. — [repo](https://github.com/TheStageAI/TheWhisper)
- **JosefAlbers/wtm** (whisper-turbo-mlx): 227 stars, last push 2026-05-25. A small MLX turbo-only implementation with a benchmark image; its segments in the README include `None` end timestamps. — [repo](https://github.com/JosefAlbers/wtm)

### Inferences
- The main speed gain left on M1 is probably the **Core ML/ANE encoder** (whisper.cpp, WhisperKit, Lightning-SimulWhisper, TheWhisper), not batching. That fits our finding that batching gave no speedup: on 8 GB of unified memory, batched decoding is limited by memory bandwidth.
- lightning-whisper-mlx is stale (2024) and has no turbo, word timestamps or language support in its README. Do not adopt it.
- Parakeet-based stacks (parakeet-mlx, FluidAudio) are the fastest on Apple Silicon by community reputation, but none ships a Hindi model, so they are out for now.

### Gaps
- No primary-source M1 8 GB numbers for large-v3-turbo comparing MLX, whisper.cpp+CoreML and WhisperKit. WhisperKit publishes benchmarks on a separate HF space, which was not fetched.
- The ANEForge "2x faster than Core ML" claim covers tiny to medium only; turbo/large results were not checked.

## Batched / VAD pipelines (WhisperX, faster-whisper, whisper-diarization, Silero VAD)

### Takeaway
These all target CUDA or CPU. On a Mac they run on CPU (CTranslate2 has no Metal backend), so they would be slower than the current MLX pipeline. Their reusable pieces are **Silero VAD segmentation** and **wav2vec2/CTC forced alignment** for accurate word timestamps.

### Cited Findings
- **WhisperX**: 26,718 stars, last push 2026-11-21, BSD-2. Claims "70x realtime with large-v2" (batched, faster-whisper backend, GPU). Says Whisper timestamps "can be inaccurate by several seconds" and fixes them with wav2vec2 forced alignment. Says VAD "reduces hallucination & batching with no WER degradation". New in 2026: context-aware batching with condition_on_previous_context. The GPU setup needs CUDA 12.8; otherwise it runs on CPU. — [repo](https://github.com/m-bain/whisperX)
- **faster-whisper**: 27,454 stars, last push 2026-11-25, MIT. "Up to 4 times faster than openai/whisper"; int8 on CPU; `BatchedInferencePipeline`; word timestamps; integrated Silero VAD filter. The README shows only `cuda` and `cpu` devices. — [repo](https://github.com/SYSTRAN/faster-whisper)
- **whisper-diarization**: 5,677 stars, last push 2026-08-15, BSD-2. Whisper, then `ctc-forced-aligner` timestamp correction, then MarbleNet VAD, then TitaNet speakers, then punctuation realignment. Has `--language` and `--batch-size` options. — [repo](https://github.com/MahmoudAshraf97/whisper-diarization)
- **Silero VAD**: 10,880 stars, last push 2026-11-26, MIT. Processes a 30 ms+ chunk in under 1 ms on a single CPU thread; has an ONNX backend; trained on corpora covering more than 6,000 languages. — [repo](https://github.com/snakers4/silero-vad)
- **stable-ts**: 2,292 stars, **archived**, last push 2026-05-30, MIT. **whisper-timestamped**: 2,866 stars, last push 2026-09-28, **AGPL-3.0**. — [stable-ts](https://github.com/jianfch/stable-ts), [whisper-timestamped](https://github.com/linto-ai/whisper-timestamped)

### Inferences
- Replacing ffmpeg silencedetect with Silero VAD (ONNX, CPU, under 1 MB) is cheap and language-agnostic. It should give cleaner 30 s window cuts on lectures with background noise or music. whisper.cpp bundles it if we switch runtimes.
- If segment timestamps prove off by seconds, a CTC forced-alignment pass (the whisper-diarization / WhisperX approach) is the known fix. Devanagari plus Roman Hinglish makes aligner choice non-trivial (see Gaps).
- Avoid whisper-timestamped (AGPL) and stable-ts (archived) as dependencies.

### Gaps
- No source checked for a Hindi or Hinglish wav2vec2 alignment model that WhisperX supports by default, or for how alignment handles mixed-script output.

## Indic ASR repos and Hindi fine-tuned checkpoints (MLX/CoreML availability)

### Takeaway
A Hinglish fine-tune of **large-v3-turbo** (Oriserve Apex) already has a community **MLX conversion** that loads with `mlx_whisper.transcribe`. It is the lowest-effort accuracy upgrade for the current pipeline. IndicConformer has ONNX and Core ML community ports but would need a new inference path.

### Cited Findings
- **Oriserve/Whisper-Hindi2Hinglish-Apex**: base model `openai/whisper-large-v3-turbo`, Apache-2.0, 4,631 downloads, last modified 2025-10-29. Fine-tuned "on noisy Indian-accented audios". WER is computed after the Hindi ground truth was "transliterated to Hinglish", so the output is Roman-script Hinglish. Card WER values include 29.79, 35.96 and 47.64 (Indic-Voices). — [HF](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex)
- **knownsense/whisper-hindi-apex-mlx**: "MLX-converted weights for Oriserve/Whisper-Hindi2Hinglish-Apex", weights.npz, "MLX Whisper compatible", usage `mlx_whisper.transcribe(path_or_hf_repo="knownsense/whisper-hindi-apex-mlx", ...)`. Apache-2.0, 51 downloads, 2026-03-27. A 4-bit MLX variant also exists: getzenproducts/whisper-hindi2hinglish-apex-mlx-4bit (27 downloads). — [HF](https://huggingface.co/knownsense/whisper-hindi-apex-mlx), [4-bit](https://huggingface.co/getzenproducts/whisper-hindi2hinglish-apex-mlx-4bit)
- **Oriserve/Whisper-Hindi2Hinglish-Prime** (large-v3 base, Apache-2.0) and **-Swift** (Apache-2.0). The Prime card says "A better version of this model is available: … Apex". — [Prime](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Prime)
- **Trelis/whisper-hinglish-preview**: Whisper-large-v3 specialised for Hinglish; output keeps "each in their native script". Apache-2.0, 1,112 downloads, 2026-06-18. Its WER figures: CoSHE-500 13.67 (whisper-large-v3 29.74), cs-fleurs 10.19 (33.92), hiacc-adult 12.73 (28.53), Common Voice hi 12.86 (30.82), FLEURS-hi 12.57 (27.50), FLEURS-en 6.93 (4.81). These are competitive with Sarvam Saaras-v3 and ElevenLabs Scribe-v2 on its own benchmarks. Its inference example uses the `<|notimestamps|>` prompt. — [HF](https://huggingface.co/Trelis/whisper-hinglish-preview)
- **shunyalabs/zero-stt-hinglish**: Whisper Medium base, outputs mixed-script tokens (for example "Rome में … television screens"), OpenRAIL license. — [HF](https://huggingface.co/shunyalabs/zero-stt-hinglish)
- **vasista22/whisper-hindi-large-v2**: Apache-2.0, 51 likes, last modified 2023-04-24. Points to whisper-jax for fast inference (GitHub vasistalodagala/whisper-finetune: 372 stars, last push 2023-05-23). — [HF](https://huggingface.co/vasista22/whisper-hindi-large-v2), [repo](https://github.com/vasistalodagala/whisper-finetune)
- **ARTPARK-IISc/whisper-large-v3-vaani-hindi**: large-v3 fine-tuned on about 718 hours of Hindi; Gramvaani WER 25.11; Apache-2.0; 4,988 downloads. — [HF](https://huggingface.co/ARTPARK-IISc/whisper-large-v3-vaani-hindi)
- **AI4Bharat/vistaar (IndicWhisper)**: 102 stars, last push 2025-06-08, MIT. 10,700+ hours across 12 languages. Hindi subset average WER: IndicWhisper 13.6 vs Google STT 23.9 vs Azure 20.0. — [repo](https://github.com/AI4Bharat/vistaar)
- **AI4Bharat/IndicConformerASR**: 112 stars, last push 2025-06-20, MIT. Needs the AI4Bharat NeMo fork (29 stars). Per-language `.nemo` checkpoints including Hindi (hybrid RNNT large) and a 600M multilingual model. — [repo](https://github.com/AI4Bharat/IndicConformerASR)
- **ai4bharat/indic-conformer-600m-multilingual** (HF): 200,608 downloads, MIT, **gated**. Its repo files are ONNX (encoder, ctc_decoder, per-language joint nets including `joint_post_net_hi.onnx`). Community ports: OpenVoiceOS/ai4bharat-indicconformer-hi-onnx (MIT, 1,778 downloads) and harikanth/indic-conformer-600m-multilingual-coreml (MIT, 504 downloads, 2026-11-01). — [HF](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), [hi-onnx](https://huggingface.co/OpenVoiceOS/ai4bharat-indicconformer-hi-onnx), [coreml](https://huggingface.co/harikanth/indic-conformer-600m-multilingual-coreml)
- The `mlx-community` org has no Hindi Whisper fine-tunes in its top results; it hosts generic turbo variants (whisper-large-v3-turbo 452k downloads, -q4, -4bit). The only Hindi MLX Whisper weights found are the two Apex conversions. — [HF search](https://huggingface.co/models?search=hindi%20mlx)

### Inferences
- Oriserve Apex has the same architecture as our current model (turbo: 4 decoder layers), so throughput should match our measured ~4.5x realtime per window. The change is one `path_or_hf_repo` string. Its output is Roman-script Hinglish, which may or may not be what is wanted for NEET lecture notes.
- Trelis (large-v3, 32 decoder layers) should be several times slower to decode than turbo on M1. Prompting with `<|notimestamps|>` suggests it was trained without timestamp tokens, so its segment timestamps may degrade. Test before use, or pair it with VAD-window timestamps or forced alignment.
- The same caution applies to every HF Whisper fine-tune: many are trained with `<|notimestamps|>`. Our pause-cut window design, where timestamps come from window offsets, already hedges against this.
- IndicConformer (CTC/RNNT, 600M) would likely be fast through ONNX Runtime on CPU, but it outputs Devanagari Hindi only and would need a separate timestamp path.

### Gaps
- No independent M1 speed or WER check for the knownsense MLX conversion; the conversion script is mentioned but not published in the card.
- The Apex WER table's dataset labels were only partly parsed (Indic-Voices = 47.64 confirmed; the other two values' datasets are unconfirmed).
- The IndicConformer HF card is gated, so its WER and timestamp details could not be read.

## YouTube / playlist tools that already do yt-dlp + Whisper + timestamps

### Takeaway
Many tools wrap yt-dlp and Whisper, but none found combines an MLX backend, playlist resume, VAD and Hindi/Hinglish handling. Our pipeline is already more specialised than any of them. The useful borrowings are UI and packaging ideas, not core logic.

### Cited Findings
- **nexmoe/VidBee**: 11,287 stars, last push 2026-12-12. A desktop app that downloads from 1000+ sites including playlists and channels. Local transcription with Whisper, SenseVoice, Parakeet or Qwen3-ASR; speaker labels; timestamped playback; reuses source captions when available. — [repo](https://github.com/nexmoe/VidBee)
- **chidiwilliams/buzz**: 23,437 stars, last push 2026-12-06, MIT. Offline Whisper desktop app. — [repo](https://github.com/chidiwilliams/buzz)
- **thewh1teagle/vibe**: 8,411 stars, last push 2026-12-01, MIT. — [repo](https://github.com/thewh1teagle/vibe)
- **pluja/anysub** (formerly Whishper): 3,117 stars, AGPL-3.0. **kaixxx/noScribe**: 2,292 stars, GPL-3.0. **jhj0517/Whisper-WebUI**: 2,905 stars, Apache-2.0, last push 2025-12-29. — [anysub](https://github.com/pluja/anysub), [noScribe](https://github.com/kaixxx/noScribe), [Whisper-WebUI](https://github.com/jhj0517/Whisper-WebUI)
- **Dicklesworthstone/bulk_transcribe_youtube_videos_from_playlist**: 700 stars, last push 2025-02-27. Uses faster-whisper with CUDA; outputs per-segment timestamps and a confidence score (normalized log probability). The README mentions unique-naming of downloads but no resume, VAD or language-ID features. — [repo](https://github.com/Dicklesworthstone/bulk_transcribe_youtube_videos_from_playlist)
- **m1guelpf/yt-whisper**: 1,440 stars, last push 2024-01-16 (stale). — [repo](https://github.com/m1guelpf/yt-whisper)
- Small MLX-based YouTube transcribers: mathiaschu/watch (178 stars, yt-dlp + mlx-whisper), RayFernando1337/MLX-Auto-Subtitled-Video-Generator (465 stars, last push 2025-04-26), EllieKu/mlx-whisper-youtube-transcriber (1 star). Playlist-specific: BayramAnnakov/youtube-playlist-to-markdown (25 stars; prefers official captions, falls back to Whisper; progress tracking), jjohnnystwsss/yt-playlist-subs (1 star; manual/auto subs, then Whisper for videos without captions). — [watch](https://github.com/mathiaschu/watch), [MLX-Auto-Subtitled](https://github.com/RayFernando1337/MLX-Auto-Subtitled-Video-Generator), [playlist-to-markdown](https://github.com/BayramAnnakov/youtube-playlist-to-markdown), [yt-playlist-subs](https://github.com/jjohnnystwsss/yt-playlist-subs)
- Long-form streaming alternatives: ufal/whisper_streaming (3,684 stars, MIT), collabora/WhisperLive (4,377 stars, MIT). — [whisper_streaming](https://github.com/ufal/whisper_streaming), [WhisperLive](https://github.com/collabora/WhisperLive)

### Inferences
- An idea worth borrowing (VidBee, playlist-to-markdown, yt-playlist-subs): check YouTube's own (auto) captions first and run ASR only when they are missing or poor. For Hindi lectures, YouTube auto-captions may be low quality, so they are better used as a fallback or a sanity check than as a replacement.
- Dicklesworthstone's per-segment confidence (avg log-prob) metadata is cheap to copy for flagging low-confidence windows for re-decode.

### Gaps
- Resume and checkpoint support was not verified in any tool beyond README text. None of the READMEs checked advertises per-video resume.

## Projects handling code-switched Hinglish specifically

### Takeaway
Hinglish-specific work exists almost entirely as **Hugging Face Whisper fine-tunes** (Oriserve, Trelis, Shunya), not as maintained GitHub pipelines. GitHub repos tagged Hinglish ASR have 0 to 3 stars and are mostly student or hackathon projects or evaluation harnesses.

### Cited Findings
- GitHub search for "hinglish asr" found only small repos: vineetdev/optuna-tuned-hinglish-asr (3 stars), priyalrathore003/hinglish-asr-eval (0 stars; a WER/CER harness for code-switched Hindi-English), Iam-Master/hinglish-asr-models (0 stars; a tracker of Hinglish ASR models with Roman-script output), and others with 0 to 1 star. — [GitHub search](https://github.com/search?q=hinglish+asr&type=repositories), [hinglish-asr-eval](https://github.com/priyalrathore003/hinglish-asr-eval), [hinglish-asr-models](https://github.com/Iam-Master/hinglish-asr-models)
- The script choice differs by model: Oriserve gives Roman-script Hinglish, while Trelis and Shunya give each language in its native script (Devanagari Hindi with Latin English). — [Oriserve Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex), [Trelis](https://huggingface.co/Trelis/whisper-hinglish-preview), [Shunya](https://huggingface.co/shunyalabs/zero-stt-hinglish)
- Trelis publishes a code-switched benchmark dataset, Trelis/CoSHE-500, usable as an eval set. — [HF dataset](https://huggingface.co/datasets/Trelis/CoSHE-500)

### Inferences
- The decision is mainly about **output script**. NEET lectures use many English technical terms, and mixed-script output (Trelis or Shunya style) keeps those terms readable. Roman-script output (Oriserve) is easier to search but loses Devanagari.
- Recommended experiment order:
  1. Swap in `knownsense/whisper-hindi-apex-mlx`. This needs zero code change, and speed should stay the same.
  2. Convert Trelis with mlx-examples `convert.py -q` and A/B test it on a few lecture windows for WER, speed and timestamp drift.
  3. Optionally replace silencedetect with Silero VAD.

### Gaps
- No public Hinglish benchmark on *lecture* audio (long-form, single speaker, educational vocabulary) was found. All published WERs are on read or conversational short clips.
