# Code-switched Hindi-English (Hinglish) ASR and language identification

Scope: how to transcribe (not translate) Hindi-English lecture speech. Covers datasets, how Whisper behaves, LID granularity, Indic-specialized models, output script, and vocabulary biasing. Only peer-reviewed or arXiv papers are cited. "Verified from full text" means I read the PDF or HTML. "Abstract/snippet only" means I saw only the abstract or a search snippet.

## 1. Code-switched ASR datasets, approaches, and WER numbers

### Takeaway
MUCS 2021 is the standard Hindi-English code-switching benchmark, and it is close to the user's use case: about 100 h of spontaneous spoken technical tutorials with English terms mixed into Devanagari text. On its blind set the best numbers I found are about 25-27% WER. Off-the-shelf Whisper-small scores far worse (>260% WER) until it is fine-tuned.

### Cited Findings
- MUCS 2021 (Diwan et al., Interspeech 2021, arXiv:2104.00235) has two subtasks. One is multilingual ASR in 6 languages. The other is code-switching ASR for Hindi-English and Bengali-English. Together they hold about 600 h of transcribed speech. The organizers' baselines got 30.73% WER (multilingual) and 32.45% WER (code-switching, both pairs pooled). — [Diwan et al. 2021, arXiv:2104.00235](https://arxiv.org/abs/2104.00235); [ISCA](https://www.isca-archive.org/interspeech_2021/diwan21_interspeech.html)
- Details of the MUCS Hindi-English set, as described in the CLEAR paper (verified from full text). It comes from spoken tutorials on technical topics, recorded at 16 kHz. Size is about 100 h: train 89.86 h, test 5.18 h, blind 6.24 h. 85.88%, 81.88% and 95.55% of utterances in train, test and blind are code-switched. Train and test share about 33.9% of their sentences, so only the blind set (2.1% overlap) is a fair test. English words appear in Latin script inside Devanagari text, e.g. "तो electricity bill option पर click करें". Spoken punctuation is written as symbols (e.g. "<" for "lesser"). Data is on OpenSLR 104. — [Kumar & Akhtar, "CLEAR: Code-Mixed ASR with LLM-Driven Rescoring", ICNLSP 2025](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- Results on the MUCS Hindi-English blind set (CLEAR, Table 2, verified). S = strict WER, P = punctuation-normalized WER, T = transliteration-normalized WER:

  | System | S | P | T |
  |---|---|---|---|
  | Kaldi TDNN baseline | 28.90 | – | 26.20 |
  | E2E Transformer | 33.65 | – | 29.80 |
  | PromptingWhisper (large, zero-shot, `<\|hi\|><\|en\|>` tags) | 42.10 | 41.72 | 34.75 |
  | Whisper-small, zero-shot | 266.5 | 265.84 | 263.30 |
  | Whisper-small, full fine-tune | 32.16 | 31.64 | 28.54 |
  | Whisper-small, frozen-encoder fine-tune | 31.12 | 30.58 | 27.15 |
  | CLEAR (Whisper-small, frozen encoder, descriptive prompt, GPT-2 rescoring at beam 5) | 26.9 | 26.46 | 25.04 |

  — [CLEAR, ICNLSP 2025](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- CLEAR blames the 266% zero-shot WER on "repetitive character sequences and a lack of domain adaptation", i.e. hallucination loops. — [CLEAR](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- LLM choice for rescoring (CLEAR Table 3). The descriptive prompt alone (beam 1) gives S-WER 28.09. GPT-2 at beam 5 gives 26.9. GPT-4 at beam 5 gives the best T-WER, 24.82. Using 7-8B LLMs (LLaMA 3.1 8B, Qwen-2 7B, Mistral 7B) does not beat GPT-2. Beam 10 is slightly worse than beam 5. — [CLEAR](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- Chadha et al. (2022, arXiv:2203.16578) report 21.77 WER on Hindi-English and 28.27 on Bengali-English (search snippet only; I could not check which test split was used). — [arXiv:2203.16578](https://arxiv.org/pdf/2203.16578v2.pdf)
- Hussein et al. placed 3rd in MUCS 2021 with a 14.1% relative WER gain on Hindi-English (snippet only; no absolute number). — [arXiv:2106.05885](https://arxiv.org/pdf/2106.05885.pdf)
- A Microsoft Research Hindi-English code-switching speech corpus exists (arXiv:1810.00662). — [arXiv:1810.00662](https://arxiv.org/pdf/1810.00662)
- CS-FLEURS (Yan et al. 2025, arXiv:2509.14161) covers 113 code-switched pairs across 52 languages, including Hindi-X pairs. Per a search snippet, the paper finds that code-switched ASR suffers more when the two languages use different scripts, as Hindi and English do. — [CS-FLEURS, arXiv:2509.14161](https://arxiv.org/abs/2509.14161)

### Inferences
- The MUCS Hindi-English set is the closest public match to "Hindi lecture with English technical terms". Its transcripts keep English words in Latin script and Hindi in Devanagari, which is the usual Hinglish target format.
- What helps: fine-tune Whisper's decoder with the encoder frozen, add a short descriptive text prompt, and optionally rescore the n-best list with a small LM. Without fine-tuning, a small Whisper model is unusable on this data.

### Gaps
- I did not get the official per-pair MUCS 2021 leaderboard (Hindi-English alone).
- I found no published WER for Whisper large-v3 or large-v3-turbo zero-shot on the MUCS Hindi-English blind set.

## 2. How Whisper behaves on code-switched speech: language tokens, translation, prompting

### Takeaway
Whisper's language token stands for one language only. Under auto-detect, or when forced to one language, it often outputs a single language and translates or transliterates the rest. Several papers report that forcing the English token can still produce a translation. Other approaches: put both tokens in the prompt (`<|hi|><|en|>`), add a descriptive text prompt after `<|startofprev|>`, or use soft prompt tuning or adapters.

### Cited Findings
- Whisper's language tokens cannot directly ask for code-switched recognition, because each token represents one language. Peng et al. instead put two language tokens (e.g. zh and en) in the prompt; this is "PromptingWhisper". — [Peng et al., "Prompting the Hidden Talent of Web-Scale Speech Models for Zero-Shot Task Generalization", Interspeech 2023, arXiv:2305.11095](https://arxiv.org/pdf/2305.11095)
- On Hindi-English (MUCS blind set), PromptingWhisper (Whisper-large, `<|hi|><|en|>`) gets 42.10 S-WER / 34.75 T-WER zero-shot. That beats zero-shot Whisper-small (266.5) but is clearly worse than fine-tuned models (about 27-32). — [CLEAR, ICNLSP 2025](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- Yang et al. proposed a Language-Fusion Prompt that blends the English and Chinese language embeddings. Yang et al. 2024c added a dedicated `<|en-zh|>` token. — [arXiv:2311.17382](https://arxiv.org/html/2311.17382v1); cited in [CLEAR](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- A 2024 study of how Whisper understands prompts found that it can ignore incorrect language tokens and attend to the correct ones, and that English prompts often beat Mandarin prompts even on Mandarin data (snippet only). — [arXiv:2406.05806](https://arxiv.org/html/2406.05806v1)
- CLEAR's descriptive prompt goes after `<|sop|>`, in this order: `<|sop|><prompt><|hi|><|transcribe|><|notimestamps|>`. The best prompt was short ("This transcript is a code-switched text. Mix of devnagri and english words are present. Text is related to tutorials on academic or technical subjects."). Longer prompts with examples, or per-utterance language-pattern prompts, often failed. The paper attributes this partly to Whisper's 224-token prompt limit. — [CLEAR](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- **Forced English can translate.** On Arabic-English code-switching, "even when the decoding language was set to English, Whisper performed a translation task even when specifying the task as 'transcription'". With no language set, the output was only transliterations (snippet only). — [Casablanca, arXiv:2410.04527](https://arxiv.org/pdf/2410.04527)
- **Auto-detect translates.** CoSE-E (Gupta et al., SALMA workshop @ EMNLP 2026, arXiv:2609.35645) found that without a specified language, Whisper "detects a single language and translates the rest of the speech into English". The authors call this "a decoding-mode failure, not a larger version of the same code-switching cost". Whisper WER: ES/EN .161, FR/EN .434, DE/EN .615, ZH/EN 1.494 (CER 2.516). The benchmark has no Hindi-English pair. — [CoSE-E, arXiv:2609.35645](https://arxiv.org/html/2609.35645)
- On Mandarin-English, Whisper replaced Chinese entities with their English equivalents: "semantically correct" but not faithful to what was said. — [CS-Dialogue, arXiv:2502.18913](https://arxiv.org/pdf/2502.18913)
- Further adaptation work, all on Mandarin-English, not Hindi: soft prompt tuning for code-switched ASR that keeps prior language knowledge (arXiv:2506.21576); encoder refining plus language-aware decoding (arXiv:2412.16507); supervised fine-tuning with GELU adapters (arXiv:2506.00291). — [arXiv:2506.21576](https://arxiv.org/pdf/2506.21576v1); [arXiv:2412.16507](https://arxiv.org/pdf/2412.16507); [arXiv:2506.00291](https://arxiv.org/html/2506.00291v1)
- Tripathi, Gothi & Wasnik (ICASSP 2025, arXiv:2412.19785) apply prompt-tuning with language-family information plus a new tokenizer to Whisper small, medium and large on Indian languages. The tokenizer "significantly reduces inference time" because it generates fewer tokens (abstract only; no numbers seen). — [arXiv:2412.19785](https://arxiv.org/abs/2412.19785)

### Inferences
- For Hindi-dominant lectures, decode with `language=hi, task=transcribe`, not `en`. Several papers on other language pairs show that forcing English, or leaving auto-detect on, risks translating the Hindi into English. I found no paper testing this directly on Hindi-English.
- A short descriptive prompt ("Hinglish, Devanagari plus English words, technical lecture") is cheap and backed by evidence. Keep it well under 224 tokens.

### Gaps
- I found no peer-reviewed measurement of Whisper large-v3 with `language=en` vs `language=hi` on Hindi-English lecture audio. The translation behavior is documented for Arabic-English and for auto-detect on European and Mandarin pairs.
- I found no "CS-Whisper" paper specifically for Hindi-English.

## 3. Frame- and segment-level spoken language identification for code-switching

### Takeaway
Frame-level LID for Hindi-English exists as a research task, typically with 200 ms frames. Newer systems skip a separate LID step: they emit a language tag per text token or learn frame-level language labels jointly with ASR. Utterance-level LID, like Whisper's, cannot represent switches inside an utterance.

### Cited Findings
- In the code-switched spoken LID shared task, Task B is frame-level LID over contiguous 200 ms audio segments with three classes: silence, the primary language, and English. Hindi-English is among the corpora listed. — [Code-switching LID challenge 2020 (HAL)](https://hal.archives-ouvertes.fr/hal-03091792/file/code-switching-2020.pdf)
- A 2019 attention-based end-to-end joint LID system was evaluated on a Hindi-English code-switching corpus (snippet only). — [arXiv:1907.06342](https://arxiv.org/abs/1907.06342v1)
- NVIDIA's Concatenated Tokenizer (Dhawan, Rekesh & Ginsburg, arXiv:2306.08753, 2023) reuses monolingual tokenizers so the ASR model emits a language ID with every text token. It reports SOTA on the Miami Bangor code-switching set and evaluates English-Hindi and English-Spanish. Its spoken LID is 98%+ accurate on out-of-distribution FLEURS. It also builds code-switching training data from monolingual sources. — [arXiv:2306.08753](https://arxiv.org/abs/2306.08753)
- Frame-level language labels rarely come with ground truth. A 2024 paper derives pseudo frame labels by aligning frames to token-level language labels, then adds a frame-level language classifier to the encoder (not Hindi-specific). — [arXiv:2403.05887](https://arxiv.org/pdf/2403.05887)
- Microsoft Research showed that acoustic features alone can tell apart different styles of code-switching in Hindi-English and Spanish-English corpora. — [Microsoft Research, "Automatic detection of code-switching style"](https://microsoft.com/en-us/research/uploads/prod/2018/05/automatic_detection_cs_style_cameraready.pdf)
- Other work on frame- and token-level language bias: Liu et al. 2023a/2024a add language biases at token and frame level; Aditya et al. 2024 identify the attention heads that carry language identity (as surveyed in CLEAR). — [CLEAR related work](https://aclanthology.org/2025.icnlsp-1.33.pdf)

### Inferences
- In Hinglish lectures, switches happen inside sentences at the word level, so segment-level LID followed by per-language ASR would split mid-phrase and fail. A single model that handles both languages is the practical choice: Whisper with `hi`, or a code-switching fine-tune. Token-level language tags (concatenated tokenizer) can then decide which script to output.

### Gaps
- I found no paper that directly measures accuracy against granularity (e.g. 200 ms vs 1 s vs utterance) for Hindi-English.

## 4. Indic-specialized ASR models compared with Whisper on Hindi

### Takeaway
AI4Bharat models clearly beat generic Whisper on Hindi. IndicWhisper (Whisper-medium, 769M, fine-tuned) has 13.6% average WER on the Hindi Vistaar benchmarks. On the Lahaja accent benchmark, Whisper large-v3 scores 32.4% WER against 14.3% for AI4Bharat's Conformer-L IndicASR. Their training transcripts are all Devanagari, so English words come out in Devanagari.

### Cited Findings
- **Vistaar / IndicWhisper** (Bhogale et al., Interspeech 2023, arXiv:2305.15386; verified from full text). There are 59 benchmarks across 12 languages. The training set is 10.7K h, of which Hindi is about 2,150 h; it draws on Shrutilipi (6,457 h across all languages), Kathbath, MUCS, FLEURS and others. IndicWhisper is Whisper-medium (769M params, 24+24 layers) fine-tuned per language. Decoding forces `<|transcribe|>` and the language token. It has the lowest WER on 39/59 benchmarks, with an average reduction of 4.1 WER. It beats IndicWav2Vec on 45/59 and Google STT on 57/59. — [Bhogale et al. 2023, Interspeech PDF](https://www.isca-archive.org/interspeech_2023/bhogale23_interspeech.pdf); [arXiv:2305.15386](https://arxiv.org/abs/2305.15386)
- Hindi WER (%) on the Vistaar benchmarks (Table 3):

  | Model | Kathbath | K-Hard | FLEURS | CommonVoice | IndicTTS | MUCS | GramVaani | Avg |
  |---|---|---|---|---|---|---|---|---|
  | Google STT | 14.3 | 16.7 | 19.4 | 20.8 | 18.3 | 17.8 | 59.9 | 23.9 |
  | IndicWav2Vec (317M) | 12.2 | 16.2 | 18.3 | 20.2 | 15.0 | 22.9 | 42.1 | 21.0 |
  | Azure STT | 13.6 | 15.1 | 24.3 | 14.6 | 15.2 | 15.1 | 42.3 | 20.0 |
  | NVIDIA Conformer-M (30M) | 14.0 | 15.6 | 19.4 | 20.4 | 12.3 | 12.4 | 41.3 | 19.4 |
  | NVIDIA Conformer-L (120M) | 12.7 | 14.2 | 15.7 | 21.2 | 12.2 | 11.8 | 42.6 | 18.6 |
  | IndicWhisper (769M) | 10.3 | 12.0 | 11.4 | 15.0 | 7.6 | 12.0 | 26.8 | 13.6 |

  Caveat: the "MUCS" column here is the monolingual Hindi read-speech subtask, not the Hindi-English code-switching set. Vanilla Whisper is not in this table. — [Bhogale et al. 2023](https://www.isca-archive.org/interspeech_2023/bhogale23_interspeech.pdf)
- **LAHAJA** (Javed et al. 2024, arXiv:2408.11440) has 12.5 h of Hindi from 132 speakers in 83 districts, read and extempore, and includes English-Hindi code-mixed content "written in Devanagari script". WER: MMS (300M) 34.4; **Whisper large-v3 (1550M) 32.4**; Azure 28.6; Google Chirp (USM) 22.3. AI4Bharat Conformer-L hybrid RNNT-CTC IndicASR scores 19.4 trained on IndicVoices Hindi only, 18.6 with synthetic English transliterated into Devanagari via IndicXlit, 16.7 trained multilingual, and **14.3** trained on Vistaar + Spring-Inx + IndicVoices. Errors are higher for North-East and South Indian speakers and on content heavy in named entities and specialized terms. — [LAHAJA, arXiv:2408.11440](https://arxiv.org/html/2408.11440)
- **IndicVoices** (Javed et al., Findings of ACL 2024, arXiv:2403.01926) has 7,348 h across 22 languages, of which 1,639 h are transcribed. It trains IndicASR, the first ASR covering all 22 scheduled languages; this Conformer family is what AI4Bharat releases as "IndicConformer". — [arXiv:2403.01926](https://arxiv.org/pdf/2403.01926); [ACL Anthology](https://aclanthology.org/2024.findings-acl.639.pdf)
- **Svarah** (Javed et al., Interspeech 2023, arXiv:2305.15760) has 9.6 h of Indian-accented English from 117 speakers. Its evaluation of 6 open and 2 commercial ASR systems finds "clear scope for improvement" on Indian accents (I did not get per-model numbers). — [arXiv:2305.15760](https://arxiv.org/abs/2305.15760)
- Newer Hindi benchmarks: Vaani Benchmark V1.0 (arXiv:2606.21408) reports Vaani is harder than Lahaja for all five systems tested (+0.6 to +7.1 points), with IndicConformer showing the largest gap (snippet only). — [arXiv:2606.21408](https://arxiv.org/pdf/2606.21408)

### Inferences
- Model sizes relevant to an 8 GB M1: IndicWhisper is Whisper-medium (769M, roughly 1.5 GB in fp16). Conformer-L is roughly 120M params (the NVIDIA Hindi model in Vistaar is 120M). IndicWav2Vec is 317M. Whisper large-v3 is 1550M. All fit in 8 GB for inference; the Conformer and wav2vec models are much lighter.
- Indic models are trained on Devanagari-only transcripts. For a NEET lecture they will write "डीएनए", "माइटोकॉन्ड्रिया" and so on in Devanagari, not "DNA" or "mitochondria". Whether that is acceptable depends on the output format the user wants.

### Gaps
- I did not get IndicConformer's official Hindi WER on Vistaar from the IndicVoices paper itself. A third-party Hugging Face card claims about 12.09% average with a KenLM, but it is not a paper and is not cited here as evidence.
- I found no head-to-head paper comparing IndicWhisper or IndicConformer with Whisper on the MUCS Hindi-English code-switching set.
- I could not reach the Shrutilipi (Bhogale et al., ICASSP 2023) or IndicWav2Vec (Javed et al., AAAI 2022) papers in this session. Their details here come only from Vistaar's description: Shrutilipi supplies 6,457 h of training data, and IndicWav2Vec is wav2vec2-Large with 317M params.

## 5. Output script: Devanagari vs romanized English words

### Takeaway
Benchmarks disagree on script. MUCS Hindi-English keeps English words in Latin script. Lahaja and the AI4Bharat corpora write them in Devanagari. Because of this, the field reports transliteration-normalized WER (T-WER), which typically comes out 2-8 points lower than strict WER on the same output.

### Cited Findings
- MUCS Hindi-English transcripts mix scripts ("यह मैंने search engine list नामक एक dialog box खुलता है"). T-WER replaces predicted Devanagari transliterations (e.g. डिस्क्रिप्शन) with their English form before scoring. In Table 2 the strict-minus-T-WER gap is about 2-8 points (e.g. Whisper-small FT 32.16 vs 28.54; PromptingWhisper 42.10 vs 34.75). — [CLEAR](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- Lahaja's code-mixed content "is in English but written in Devanagari script". Training used IndicXlit to transliterate English transcripts into Devanagari. This synthetic data helped only the smallest-data model (about 1 WER point) and did not help the larger models. — [LAHAJA](https://arxiv.org/html/2408.11440)
- Earlier work addressed cross-script homophones with a WX-based common pronunciation scheme (Srivastava & Sitaram 2018) and with homophone-extension beam search (Chung et al. 2022). Cross-lingual homophones (English "bill" vs Hindi बिल, "hole") are a known error source. — [CLEAR related work](https://aclanthology.org/2025.icnlsp-1.33.pdf)
- CS-FLEURS reports that code-switched ASR is harder when the two languages use different scripts (snippet). — [arXiv:2509.14161](https://arxiv.org/abs/2509.14161)

### Inferences
- For readable NEET lecture transcripts, the MUCS convention (Hindi in Devanagari, English terms in Latin) is the most usable. It is also what Whisper with `hi` plus a "Devanagari and English words" prompt was pushed toward in CLEAR.
- If an Indic model outputs English terms in Devanagari, a back-transliteration step from Devanagari to Latin, applied to English-origin tokens, can restore the mixed format. IndicXlit is AI4Bharat's transliteration model, used in Lahaja for the opposite direction.

### Gaps
- I found no paper that measures the accuracy of Devanagari-to-Latin back-transliteration as an ASR post-processing step for Hinglish.

## 6. Contextual biasing / vocabulary prompting for domain terms without fine-tuning

### Takeaway
Options that leave Whisper's weights untouched exist: initial-prompt word lists, TCPGen-style neural biasing, trie-based decoding constraints, and small learned prompt tokens. Plain prompting is weaker and has limits: Whisper expects the previous segment's text, prompts cap at 224 tokens, and long prompts can trigger hallucination.

### Cited Findings
- Whisper with TCPGen keeps Whisper's parameters frozen. With a 1,000-word biasing list it considerably reduces errors on the biasing words, and it works better on domain-specific data. — [Sun et al., "Can Contextual Biasing Remain Effective with Whisper and GPT-2?", Interspeech 2023, arXiv:2306.01942](https://arxiv.org/pdf/2306.01942)
- CB-Whisper (arXiv:2309.09552) notes that Whisper's prompt slot expects the previous segment's transcription, not a list of keywords, and that long prompts are costly and can cause hallucinations. — [arXiv:2309.09552](https://arxiv.org/pdf/2309.09552v2)
- "Contextual Biasing to Improve Domain-specific Custom Vocabulary Audio Transcription without Explicit Fine-Tuning of Whisper Model" (arXiv:2410.18363) addresses exactly this question (body not read). — [arXiv:2410.18363](https://arxiv.org/pdf/2410.18363)
- With a frozen Whisper, a prefix-trie biasing module plus synthetic pronunciation variants from TTS gives 18% and 21% relative overall WER reduction (arXiv:2508.17796). — [arXiv:2508.17796](https://arxiv.org/pdf/2508.17796)
- KG-Whisper-PT keeps the whole model frozen and learns only about 15K prompt-token parameters, matching or beating other methods on generalization (arXiv:2406.02649). — [arXiv:2406.02649](https://arxiv.org/html/2406.02649v1)
- For comparison, instruction fine-tuning for biasing improves rare-word recognition by 45.6% over a prompting baseline (arXiv:2502.11572); this one does require fine-tuning. — [arXiv:2502.11572](https://arxiv.org/html/2502.11572v2)
- Lahaja finds ASR errors concentrate in content heavy with named entities and specialized terminology. — [LAHAJA](https://arxiv.org/html/2408.11440)

### Inferences
- The zero-cost option is a short `initial_prompt` with about 20-50 key NEET terms in the target script plus a Hinglish style hint. It is bounded by the 224-token limit and by hallucination risk. Trie- or TCPGen-style biasing needs decoder-level changes, which off-the-shelf whisper.cpp / MLX pipelines may not expose.

### Gaps
- I found no paper that evaluates biology or medical term biasing on Hindi-English code-switched audio.
- I did not see numeric results from arXiv:2410.18363 or arXiv:2306.01942 beyond the abstracts and snippets.
