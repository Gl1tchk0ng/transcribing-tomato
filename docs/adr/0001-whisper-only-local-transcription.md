# ADR 0001: Always transcribe with local Whisper (mlx-whisper, large-v3-turbo)

- Status: Accepted
- Date: 2026-12-12

## Context
Transcripts feed another project that needs exact text and accurate timestamps.
The source videos are NEET lectures, mostly Hindi/Hinglish and often 2–3 h long.
The machine is an M1 with 8 GB RAM.

## Options considered
1. **YouTube captions (youtube-transcript-api / yt-dlp subs).** Fast, but most of these videos only have auto-generated captions, and those are poor for Hinglish. Rejected by the user.
2. **Cohere transcribe 2.0 nano (CoreML int8).** Small (0.5 GB) and Apple Neural Engine native, but it has no Hindi among its 14 languages. It is also shaped for realtime 12 s windows. Rejected.
3. **Whisper large-v3-turbo via mlx-whisper.** About 1.6 GB, runs on Apple Silicon GPU, supports Hindi, and gives segment and word timestamps. Chosen.
4. whisper.cpp + CoreML. Same model family, but more build steps from Python. Not needed.

## Decision
Every video goes through yt-dlp (bestaudio) and then mlx-whisper. There is no caption path.
Output per video:
- `transcripts/<id>.txt`: line 1 is the YouTube URL, line 2 the title, then `[HH:MM:SS] text` per segment.
- `transcripts/<id>.json`: the raw Whisper result (word timestamps only with `--words`; see ADR 0002).

Runs skip finished videos, so a crashed playlist run can be resumed.

## Consequences
- A 2.5 h lecture takes minutes to tens of minutes on an M1 instead of seconds.
- `condition_on_previous_text=False` trades a little cross-segment context for protection against Whisper repetition loops on long audio.
- Language is auto-detected by default. Pass `--language hi` or `--language en` to force it.
