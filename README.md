# yt-hinglish-transcribe: local transcription of long code-switched YouTube videos

Give it a YouTube video or playlist URL. It writes an exact, timestamped transcript for each video, and the first line of each transcript is the video's YouTube link. Everything runs locally with Whisper-class models on [MLX](https://github.com/ml-explore/mlx). It is built for long lectures that mix languages mid-sentence, such as Hindi-English ("Hinglish"). The test material was 2–3 hour NEET biology lectures. It **never uses YouTube auto-captions**. That is by design: the transcripts feed work that needs the exact spoken text and accurate timestamps, and auto-captions are poor at both for code-switched speech.

> **Apple Silicon only.** MLX runs only on Apple Silicon Macs. Tested on an M1 with 8 GB RAM. An NVIDIA port is on the roadmap.

## Requirements and install

| Need | How to get it |
|---|---|
| macOS on Apple Silicon (M1 or later) | — |
| [uv](https://docs.astral.sh/uv/) (Python ≥ 3.13 is managed by uv) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| ffmpeg | `brew install ffmpeg` |
| Python dependencies (mlx-whisper, yt-dlp, torchaudio, silero-vad) | `uv sync` |

Models download from Hugging Face on first use. `mlx-community/whisper-large-v3-turbo` is about 1.6 GB.

If the MMS aligner download (used by `align.py`) fails with an SSL certificate error, which happens on python.org builds of Python, point it at certifi's bundle:

```sh
SSL_CERT_FILE=$(uv run python -c "import certifi;print(certifi.where())") uv run python align.py ...
```

Run the tests with `uv run pytest`.

## Usage

### Transcribe a video or playlist

```sh
uv run python transcribe.py <youtube-url> [--out transcripts] [--language hi] [--chunk-min 10] [--words] [--model ...]
```

| Flag | Default | Meaning |
|---|---|---|
| `--out` | `transcripts` | Output folder. Audio is cached in `<out>/audio/` and deleted after each video. |
| `--language` | auto-detect | Force a language, e.g. `hi` or `en`. The first chunk's detected language is locked in for the rest of the video. |
| `--chunk-min` | `10` | Minutes of audio decoded per pass. Lower it to use less RAM. Peak memory is about the model plus a fixed overhead, whatever the video's length. |
| `--words` | off | Per-word timestamps in the `.json`. Roughly halves the speed. |
| `--model` | `mlx-community/whisper-large-v3-turbo` | Any mlx-whisper model, e.g. `mlx-community/whisper-small-mlx` on low-RAM machines. |

Output per video:

- `transcripts/<id>.txt`: the URL, then the title, then one `[HH:MM:SS] text` line per segment.
- `transcripts/<id>.json`: the raw Whisper result.

```text
https://www.youtube.com/watch?v=<id>
<video title>

[00:38:26] मेंडल का जन्म कब हुआ
[00:38:30] ...
```

Segments that look like a Whisper repetition loop (compression ratio > 2.4) are written as `[unclear audio]` in the `.txt`. The raw text stays in the `.json`.

**Resuming:** the `.txt` file is the "done" marker. It is written to a temp file and renamed only once the video is complete. Re-running the same command skips finished videos, so you can resume a crashed or interrupted playlist run. If one video fails, the error is printed and the run moves on to the next.

### Compare pipelines on a clip (`compare.py`)

```sh
uv run python compare.py <youtube-url> [--start SEC] [--dur 300] [--modes mixed,en,hi,apex,routed] [--vad ffmpeg|silero] [--batches 1,4,8]
```

- Cuts the clip into windows of 30 s or less at pauses, then times each mode on it.
- Without `--start`, it scans the whole video and picks the slot with the most Hindi/English switches.
- Modes:
  - `mixed`, `en`, `hi`: turbo with auto, English or Hindi language tokens.
  - `apex`: the Hinglish fine-tune.
  - `routed`: see [Language routing](#language-routing-routedpy).
- `--vad` chooses how the windows are cut: ffmpeg `silencedetect` (the default) or Silero VAD.
- Writes a `report.md` and one transcript per mode to `comparisons/<id>_<start>_<vad>/`.

### Timestamp experiment (`align.py`)

```sh
uv run python align.py <youtube-url> --start 2190 [--dur 300] [--checks 10]
```

Compares two ways to get timestamps out of Apex: (A) 10 s windows, and (B) 30 s windows followed by torchaudio MMS forced alignment, which gives per-word times. It then re-transcribes random aligned lines to check the alignment.

## Results on a 5-minute test clip

All runs used an M1 with 8 GB RAM.

- Main clip: 36:30–41:30 of a Hindi-English biology lecture.
- Second clip: 46:30–51:30 of the same lecture. It is more English-heavy and was used for the routing tests.
- Times are for 300 s of audio. Expect about ±10 s of noise from run to run.
- "Looped windows" means windows lost to repetition loops (`[unclear audio]`). Each one loses up to 30 s of speech.

| Approach | Clip | Time / 300 s | × realtime | Looped windows | Notes |
|---|---|---|---|---|---|
| Built-in `mlx_whisper.transcribe` (turbo) | earlier 5-min clip | 165 s | 1.8× | – | 332 s (0.9×) with word timestamps |
| Pause-cut windows, turbo, batch 1 / 4 / 8 | 36:30 | 66.5 / 67.2 / 69.6 s | 4.51 / 4.46 / 4.31× | 3 / 12 | Batching gives no gain: the GPU is already saturated at batch 1 |
| Turbo forced `hi` | 36:30 | 56.2 s | 5.34× | 3 / 12 | Faithful text in Devanagari, with English terms transliterated |
| Turbo forced `en` | 36:30 | 55.1 s | 5.44× | – | **Translates** the Hinglish parts |
| Turbo `mixed` (auto language) | 36:30 | 58.0 s | 5.17× | – | **Translates** too: 45 of 94 lines came out as English |
| Silero VAD vs ffmpeg silencedetect (turbo `hi`) | 36:30 | 49.7 vs 67.4 s | 6.03 vs 4.45× | 3 vs 3 | No consistent gain. Silero skipped only 6 s, and the same windows looped |
| **Apex** Hinglish fine-tune | 36:30 / 46:30 | 48.0 / 48.5 s | 6.25 / 6.18× | **0** | Roman-script Hinglish. Only one timestamp per window (about 25–30 s) |
| Apex, 10 s windows | 36:30 | 179.8 s | 1.67× | – | 36 timestamps, 8.3 s apart on average. Too slow |
| **Apex + MMS forced alignment** | 36:30 | 109.4 s | 2.74× | – | 110 lines, 895 word times, 2.7 s average gap. Alignment took 47.7 s in this run; a separate timing of the model alone was 37 s on CPU vs 27 s on the M1 GPU |
| Routing with tiny LID (turbo `en` lane when English share ≥ 0.9, else Apex) | 36:30 / 46:30 | 48.1 / 54.7 s | 6.23 / 5.49× | 0 | Routed nothing to English, so the transcript matched Apex alone. Removing it saved 0–6 s |
| Routing with turbo as LID | 46:30 | 95.9 s | 3.13× | 0 | Sent 5 Hinglish windows to the `en` lane, which **translated** them. Turbo forced `hi` looped on **9/12** windows of this clip (72.8 s) |

The same moment (46:30 clip), transcribed two ways:

| Apex | Turbo, English lane |
|---|---|
| Kyon us samay mandal ko success nahin mil pai? | Why did Mendel not get success? |

## Key findings

- **Cutting at pauses beats Whisper's built-in long-form loop.** Independent windows of 30 s or less run at about 4.5–5.4× realtime, against 1.8× for `mlx_whisper.transcribe`.
- **Batching does not help on an M1.** Batch 1, 4 and 8 run at the same speed because turbo is already encoder-bound.
- **Never force or route Hinglish to English.** Whisper translates instead of transcribing. For example, "doodh" (milk) came out as "blood". The per-window English share is a continuum (0.03–0.95), so no threshold is safe.
- **Turbo forced to `hi` loops on real lectures:** 3 of 12 windows on one clip and 9 of 12 on the other. The loops come from the audio, not from how the windows are cut.
- **The Apex fine-tune fixes the loops and is the fastest option:** 0 looped windows, at about 6× realtime. Its output is Roman-script Hinglish, so some words come out ambiguous ("mandal" for Mendel).
- **Apex has no timestamp tokens.** MMS forced alignment restores line and word timestamps for about 2.7× realtime overall. That is still faster than the built-in transcribe with words (0.9×).
- **Choose the language per video, not per window.** Per-window language routing never helped on Hinglish.

**Recommended pipeline:** audio → pause cuts (windows of 30 s or less) → Apex → MMS forced aligner.

## Language routing (`routed.py`)

`compare.py --modes routed` picks a language for each window with `whisper-tiny`, then sends it down one of two paths:

| Detected language | Decoded by |
|---|---|
| Hindi or English | Apex. It handles code-switched Hindi-English by itself. |
| Any other language | Turbo, transcribing in that language |

This rule is groundwork for other languages and is **untested on non-Hindi audio**. Other regional or code-switched languages (e.g. Tamil-English) will need their own fine-tuned model to get the quality Apex gives for Hinglish.

## Status and roadmap

`transcribe.py` works end to end today with turbo. Not done yet:

- [ ] Wire the recommended Apex + MMS aligner pipeline into `transcribe.py`
- [ ] Full-lecture run with the new pipeline
- [ ] Quantized (4-bit) models for RAM headroom
- [ ] Overlap the CPU stages (download, decoding, alignment) with GPU transcription
- [ ] Split a playlist across several machines through a shared queue
- [ ] NVIDIA port using the original [Oriserve/Whisper-Hindi2Hinglish-Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) weights

## Project layout

| Path | What it is |
|---|---|
| `transcribe.py` | Main CLI: URL → `transcripts/<id>.txt` + `.json` |
| `compare.py` | Benchmark harness: modes, VAD, batch sizes on a clip |
| `routed.py` | Per-window language routing (Apex for hi/en, turbo otherwise) |
| `align.py` | Apex + MMS forced-alignment timestamp experiment |
| `tests/` | pytest tests |
| `docs/adr/` | Architecture decision records |
| `reports/` | Literature review on fast Hinglish transcription |

## Decisions

- [ADR 0001](docs/adr/0001-whisper-only-local-transcription.md): always transcribe locally with Whisper, with no caption path.
- [ADR 0002](docs/adr/0002-chunked-transcription-and-parallel-plan.md): chunked transcription for flat RAM use, and a plan for parallelism.
- [ADR 0003](docs/adr/0003-batching-and-language-lanes-findings.md): findings on batching and language lanes, and the move to Apex + alignment.

## Credits and licenses

| Component | Use |
|---|---|
| [Oriserve/Whisper-Hindi2Hinglish-Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) (Apache-2.0) | Hinglish fine-tune of Whisper large-v3-turbo |
| [knownsense/whisper-hindi-apex-mlx](https://huggingface.co/knownsense/whisper-hindi-apex-mlx) | MLX conversion of Apex |
| [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) | Whisper on Apple Silicon |
| [torchaudio MMS_FA](https://pytorch.org/audio/stable/pipelines.html) | CTC forced alignment |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Optional voice activity detection |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Playlist expansion and audio download |

Each model and library is under its own license. You are responsible for complying with YouTube's Terms of Service and the rights of the content owners for any video you download or transcribe.
