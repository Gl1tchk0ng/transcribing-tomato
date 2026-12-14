# ADR 0002: Chunked transcription (done); parallel/batched transcription (plan only)

- Status: Chunking accepted. Parallelism proposed and not built.
- Date: 2026-12-12

## Context
mlx-whisper turns the *whole* audio file into a spectrogram before it starts. For a 2 h 38 min lecture that took about 5.5 GB on an 8 GB M1. The machine swap-thrashed and progress crawled.

## Decision (built)
`transcribe_chunked` decodes `--chunk-min` minutes at a time (default 10) with ffmpeg and transcribes each chunk, then shifts segment and word timestamps by the chunk start.
- **No cut words:** the last segment of each full chunk is dropped, and the next chunk starts at that segment's start, so it is transcribed whole.
- Audio-buffer RAM per chunk is about 40 MB for 10 min, so peak memory is roughly the model (about 1.6 GB) plus a fixed overhead. It no longer grows with video length.
- **Low-RAM machines:** lower `--chunk-min`. If the model itself is too big, use a smaller Whisper (for example `--model mlx-community/whisper-small-mlx`).

## Plan (not built): parallel / batched
The rough cost:
- **N processes on one Mac GPU** would need N × 1.6 GB of model memory, all on *one* GPU. On 8 GB, 2 processes would swap again, and the GPU is already the bottleneck. Expect no speedup, likely a slowdown. **Rejected for this machine.**
- **Batched decoding:** one model, several 30 s windows per forward pass. This is the real win on a GPU, often 2–4× faster. mlx-whisper does not batch. Options are `lightning-whisper-mlx` (batched, but less proven) or our own batching over chunk windows. Revisit if single-stream speed is too slow.
- **Across machines:** one playlist split across several Macs, each running this script on part of the videos. It needs no code change, because finished videos are skipped and `--out` can point to a shared folder.

Decide after the 5-minute benchmark gives the real speed on the M1.

## Benchmark (2026-12-12, M1 8 GB, 5-min Hinglish clip, mostly idle machine)
| Config | Time for 300 s | Speed |
|---|---|---|
| chunked, segment timestamps | 165 s | **1.8× realtime** |
| chunked, + word timestamps | 332 s | 0.9× realtime |

Decision: word timestamps are **off by default** and enabled with `--words`. Segment timestamps already land about every 2 s.
Segments whose `compression_ratio` is over 2.4 (Whisper repetition loops such as "4,4,4,4…") render as `[unclear audio]` in the .txt. The raw text stays in the .json.
Chunk seams verified on real audio: chunks restarted at 1:56 and 3:54, with no duplicate or missing lines.
