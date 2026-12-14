<p align="center"><img src="assets/logo.svg" width="180" alt="Transcribing Tomato logo: a tomato wearing headphones"></p>

<h1 align="center">Transcribing Tomato 🍅</h1>

<p align="center"><b>Exact, timestamped transcripts of long Hindi-English (Hinglish) YouTube videos, locally on Apple Silicon.</b></p>

[![tests](https://github.com/Gl1tchk0ng/transcribing-tomato/actions/workflows/tests.yml/badge.svg)](https://github.com/Gl1tchk0ng/transcribing-tomato/actions/workflows/tests.yml)
![Apple Silicon only](https://img.shields.io/badge/Apple_Silicon-only-000000?logo=apple&logoColor=white)
![MLX](https://img.shields.io/badge/runs_on-MLX-ff6f00)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed_by-uv-de5fe9)
![Whisper large-v3-turbo](https://img.shields.io/badge/model-Whisper_turbo_%2B_Apex-10a37f)
![Hinglish](https://img.shields.io/badge/tested_on-Hindi_%E2%86%94_English-FF9933)
![Other languages](https://img.shields.io/badge/other_languages-possible,_untested-f59e0b)
![No auto-captions](https://img.shields.io/badge/auto--captions-never-e11d48)
![100% local](https://img.shields.io/badge/runs-100%25_local-2563eb)
![Apex: 0 looped windows](https://img.shields.io/badge/Apex-0_looped_windows-16a34a)
![Speed](https://img.shields.io/badge/speed-up_to_6%C3%97_realtime_on_M1-7c3aed)

Paste a YouTube link, get back an exact, timestamped transcript, with the video link on the first line. It works on single videos and whole playlists. It runs entirely on your Mac.

It's built for the awkward case: long lectures (2–3 hours) where the speaker switches between Hindi and English mid-sentence. Generic speech-to-text either loops on that kind of audio or quietly translates it into English. This tool tries hard to write down *what was actually said*. Our test material was NEET biology lectures, but nothing in it is specific to them.

> **Apple Silicon only.** Everything runs on [MLX](https://github.com/ml-explore/mlx), which needs an M-series Mac. It was developed and tested on an M1 with 8 GB of RAM.

It never uses YouTube's auto-captions. They're too rough on mixed-language speech, and the transcripts are meant for work that depends on exact wording and accurate timestamps.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and ffmpeg:

```bash
brew install ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/Gl1tchk0ng/transcribing-tomato.git
cd transcribing-tomato
uv sync

# Transcribe one video (the model, ~1.6 GB, downloads on the first run)
uv run python transcribe.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

A progress bar shows each 10-minute chunk as it goes. When it's done you'll find `transcripts/VIDEO_ID.txt`:

```text
https://www.youtube.com/watch?v=VIDEO_ID
Video title

[00:36:30] Hamne ye artificial selection aur domestication se banai hai.
[00:36:43] We must however recognize that though our ancestors knew about the inheritance...
```

There's also a `.json` next to it with the raw model output. (The sample above is from the Apex pipeline described below. Today's default model, Whisper turbo, writes the Hindi parts in Devanagari.)

## How to use it

### Transcribe a whole playlist

Pass the playlist link. Videos are done one at a time:

```bash
uv run python transcribe.py "https://www.youtube.com/playlist?list=PLAYLIST_ID" --out transcripts
```

If the run stops (crash, closed laptop, Ctrl-C), run the same command again. Finished videos are skipped: a `.txt` file is only written once its video is complete, so it doubles as the "done" marker. If one video fails, the error is printed and the run moves on.

### Run it on a Mac with little RAM

Audio is decoded in chunks, so memory stays flat however long the video is. Make the chunks smaller, or use a smaller model, if you're tight:

```bash
uv run python transcribe.py "URL" --chunk-min 5 --model mlx-community/whisper-small-mlx
```

### Get per-word timestamps

```bash
uv run python transcribe.py "URL" --words
```

The word times go into the `.json`. This roughly halves the speed. The faster route, forced alignment, is described below; it isn't wired into `transcribe.py` yet.

### Force a language

```bash
uv run python transcribe.py "URL" --language hi
```

By default the first chunk's detected language is locked in for the rest of the video. Don't force `en` on Hinglish audio: Whisper will translate it instead of transcribing it (see the results below).

### Compare approaches on your own video

`compare.py` takes a 5-minute slice of any video and runs several setups on it side by side, then writes a report:

```bash
uv run python compare.py "URL" --start 2190 --dur 300 --modes hi,apex,routed
```

| Mode | What it runs |
|---|---|
| `hi`, `en`, `mixed` | Whisper turbo, forced to Hindi, forced to English, or auto-detecting per window |
| `apex` | The Hinglish fine-tune (see below) |
| `routed` | Picks a language per window: Hindi or English go to Apex, any other language goes to turbo in that language |

Leave out `--start` and it scans the whole video and picks the stretch with the most language switching. Add `--vad silero` to cut windows with Silero VAD instead of ffmpeg's silence detection. Reports land in `comparisons/`.

### Get accurate timestamps from Apex

Apex writes excellent text but no timestamps inside its 30-second windows. `align.py` fixes that with a forced aligner (Meta's MMS model via torchaudio): it takes Apex's words and finds where each one is in the audio.

```bash
uv run python align.py "URL" --start 2190
```

On python.org builds of Python, the aligner download can fail with an SSL certificate error. If so, prefix the command with `SSL_CERT_FILE=$(uv run python -c "import certifi;print(certifi.where())")`.

### Use it for other languages

Hinglish is what we tested, but the pipeline isn't tied to Hindi. Pause cutting, chunking, resuming and stitching work for any language Whisper knows (about 100). Only the speech model is language-specific, and you can swap it:

```bash
# Tamil lecture, plain Whisper turbo in Tamil
uv run python transcribe.py "URL" --language ta

# Any Whisper fine-tune converted to MLX, e.g. a Telugu or Bengali model from Hugging Face
uv run python transcribe.py "URL" --model <hf-user>/<whisper-telugu-mlx> --language te

# Mixed-language video: Hindi/English windows go to Apex, anything else to turbo in its own language
uv run python compare.py "URL" --start 600 --modes routed,apex
```

Where it should help:

| Speech | Language code | Notes |
|---|---|---|
| Tamil, Tamil-English ("Tanglish") | `ta` | |
| Telugu, Telugu-English | `te` | |
| Bengali, Marathi, Gujarati, Punjabi | `bn`, `mr`, `gu`, `pa` | |
| Kannada, Malayalam | `kn`, `ml` | |
| Urdu, Urdu-English | `ur` | Close to Hindi when spoken, so Apex may already do well |
| Spanish-English, Tagalog-English, Arabic-English | `es`, `tl`, `ar` | Code-switching outside India works the same way |

**None of these have been tested yet.** Expect the same pattern we saw with Hindi: plain turbo can loop or translate on mixed-language speech, and a fine-tune trained on that language mix is what fixed it. The compare tool is the fastest way to check a new language: run `compare.py` on a 5-minute slice and read the report. One limitation: the word-timestamp aligner (`align.py`) currently expects Latin-script text, so languages written in their own script (Tamil, Bengali and so on) would first need converting to Latin letters, for example with the `uroman` tool.

## What we tried, and what we found

All tests ran on an M1 with 8 GB of RAM, on 5-minute clips of a 2 h 38 m Hindi-English lecture. The main clip was 36:30–41:30. The second, 46:30–51:30, is heavier on English and was used for the language-routing tests. Times are for those 300 seconds of audio, and the same run can vary by about ±10 s.

A "looped window" is a stretch where the model got stuck repeating itself, so up to 30 s of speech was lost.

| What we tried | Time for 5 min | Speed | Looped windows | What happened |
|---|---|---|---|---|
| Whisper's built-in long-audio mode (turbo) | 165 s | 1.8× | – | The baseline (on an earlier clip). Word timestamps made it 0.9× |
| Cutting audio at pauses into ≤30 s windows (turbo) | 66.5 s | 4.5× | 3 of 12 | 2.5× faster than the built-in mode |
| Same, batches of 4 and 8 | 67.2 / 69.6 s | 4.5 / 4.3× | – | No gain: the M1 is already busy at one window at a time |
| Turbo forced to Hindi | 56.2 s | 5.3× | 3 of 12 | Devanagari output; English terms get garbled |
| Turbo forced to English | 55.1 s | 5.4× | – | **Translates** instead of transcribing: "doodh" (milk) became "blood" |
| Turbo auto-detecting per window | 58.0 s | 5.2× | – | Also translates the English-heavy windows |
| Silero VAD instead of ffmpeg pauses | 49.7 s vs 67.4 s | – | 3 vs 3 | No reliable gain on continuous lecture speech |
| **Apex** (Hinglish fine-tune) | 48.0 s | 6.2× | **0** | Exact Hinglish in Roman script, but one timestamp per ~30 s |
| Apex with 10 s windows, for more timestamps | 179.8 s | 1.7× | – | Each short window still costs a full 30 s of work. Too slow |
| **Apex + forced alignment** | 109.4 s | 2.7× | 0 | 110 timestamped lines and a time for each of the 895 words |
| Language routing with whisper-tiny | 48.1 s | 6.2× | 0 | Sent nothing to English. Same text as Apex alone |
| Language routing with turbo as the detector (English-heavy clip) | 95.9 s | 3.1× | 0 | Sent 5 Hinglish windows to English, and they came out **translated** |

On the English-heavy clip, turbo forced to Hindi looped on 9 of 12 windows, while Apex looped on none.

Here's what translation looks like, on the same few seconds of audio:

| Apex (what she said) | Turbo's English path |
|---|---|
| Kyon us samay mandal ko success nahin mil pai? | Why did Mendel not get success? |
| aur phir aae tin pharishhte ("then came three angels") | And then three species came. |

The English version reads fine, which is exactly the problem: it isn't what was said.

### What we took away

- **Cut at pauses, and let every window stand alone.** That alone took us from 1.8× to about 4.5–5× realtime.
- **Don't bother batching on an M1.** It's limited by memory speed, not by how many windows run at once.
- **Never send Hinglish to an English model.** Whisper translates it, and the result looks plausible enough that you might not notice.
- **A fine-tuned model beats clever routing.** Apex was trained on Indian-accented Hindi with English mixed in, so it doesn't loop and doesn't translate.
- **A forced aligner gives back the timestamps.** Apex supplies the words and the aligner supplies the times, at an overall speed of about 2.7× realtime.

At 2.7× realtime, a 2.5-hour lecture takes roughly 55 minutes. Running the aligner on the GPU should bring that to about 45.

## Where it's heading

`transcribe.py` works end to end today with Whisper turbo. Next up:

- [ ] Make Apex + forced alignment the default pipeline in `transcribe.py`
- [ ] Test on a full lecture, and on other teachers
- [ ] A hand-checked reference transcript, so accuracy can be measured rather than eyeballed
- [ ] Smaller (8-bit / 4-bit) models for low-RAM Macs
- [ ] Align one window on the CPU while the GPU transcribes the next
- [ ] Split a playlist across several machines
- [ ] An NVIDIA version, using the original [Apex weights](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex)


## Background

This tool was built to support a larger project that needs exact, timestamped transcripts of long lecture videos. It's kept separate because it's useful by itself wherever spoken, mixed-language video has to become reliable text:

- **Searchable lecture archives:** find the exact moment a topic comes up in hours of classes.
- **Study notes and revision material:** turn long lectures into text that can be summarised, quizzed on or turned into flashcards.
- **Question generation and tutoring tools:** give an LLM the teacher's actual words, with timestamps that link back to the video.
- **Subtitles and accessibility:** a starting point for captions on Hinglish content, where auto-captions do badly.
- **Content repurposing:** blog posts, show notes or chapter markers from long videos and podcasts.
- **Research on code-switched speech:** a test harness (`compare.py`) for measuring how speech models handle Hindi-English switching.
- **Datasets:** timestamped transcripts for building search or retrieval over a channel's back catalogue.

## Credits

Transcribing Tomato stands on the shoulders of:

- [Apex](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Apex) by Oriserve (Apache-2.0), the Hinglish fine-tune of Whisper, used through its [MLX conversion](https://huggingface.co/knownsense/whisper-hindi-apex-mlx)
- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), which runs Whisper on Apple Silicon
- [torchaudio's MMS forced aligner](https://pytorch.org/audio/stable/pipelines.html), for word timestamps
- [Silero VAD](https://github.com/snakers4/silero-vad), for optional speech detection
- [yt-dlp](https://github.com/yt-dlp/yt-dlp), for playlists and audio downloads

Each of these has its own license.

**Please use this responsibly.** You're responsible for following YouTube's Terms of Service and respecting the rights of the people whose videos you download or transcribe.
