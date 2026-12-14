"""YouTube video/playlist -> timestamped Whisper transcripts (local, Apple Silicon via MLX).

Usage: uv run python transcribe.py <youtube-url> [--out transcripts] [--language hi]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import mlx_whisper
import yt_dlp

MODEL = "mlx-community/whisper-large-v3-turbo"  # see docs/adr/0001
mx.set_cache_limit(256 * 1024**2)  # 8 GB Macs swap-thrash if MLX keeps freed GPU buffers cached


def ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render(url: str, title: str, segments: list[dict]) -> str:
    lines = [url, title, ""]
    for seg in segments:
        text = seg["text"].strip()
        if seg.get("compression_ratio", 0) > 2.4:  # Whisper's own garbage test: repetition loop like "4,4,4,4..."
            text = "[unclear audio]"
        if text:
            lines.append(f"[{ts(seg['start'])}] {text}")
    return "\n".join(lines) + "\n"


def list_videos(url: str) -> list[dict]:
    """Expand a playlist into its videos; a single video returns itself."""
    with yt_dlp.YoutubeDL({"extract_flat": "in_playlist", "quiet": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    entries = info["entries"] if "entries" in info else [info]
    # shortcut: channel/tab URLs (nested playlists) are skipped, not expanded; pass a playlist URL instead
    return [{"id": e["id"], "title": e.get("title") or e["id"],
             "url": f"https://www.youtube.com/watch?v={e['id']}"}
            for e in entries if e and e.get("ie_key", "Youtube") == "Youtube"]


SR = 16000  # Whisper's sample rate


def load_chunk(path: Path, start: float, dur: float) -> np.ndarray:
    """Decode only [start, start+dur) seconds, so RAM stays flat however long the video is."""
    out = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start), "-t", str(dur),
                          "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def transcribe_chunked(path: Path, chunk_s: float, total_s: float | None = None, **kw) -> dict:
    segments, start, dropped = [], 0.0, None
    while True:
        audio = load_chunk(path, start, chunk_s)
        if audio.size < SR // 2:  # under 0.5 s left: nothing to transcribe
            if dropped:  # nothing left to redo it with, so keep the edge segment as it was
                segments.append(dropped)
            break
        print(f"  chunk {ts(start)} / {ts(total_s) if total_s else '?'}")
        r = mlx_whisper.transcribe(audio, **kw)
        kw["language"] = kw.get("language") or r.get("language")  # lock auto-detected language for later chunks
        segs = r["segments"]
        for seg in segs:
            seg["start"] += start
            seg["end"] += start
            for w in seg.get("words", []):
                w["start"] += start
                w["end"] += start
        more = audio.size >= (chunk_s - 1) * SR  # chunk came back full, so audio continues past it
        # the last segment may be cut mid-word at the chunk edge: drop it and restart the next chunk there.
        # 1 s <= offset < chunk end keeps forward progress and never skips audio past the chunk.
        if more and len(segs) > 1 and start + 1 <= segs[-1]["start"] < start + chunk_s:
            nxt, dropped, segs = segs[-1]["start"], segs[-1], segs[:-1]
        else:
            nxt, dropped = start + chunk_s, None
        segments += segs
        if not more:
            break
        start = nxt
    for i, seg in enumerate(segments):
        seg["id"] = i
    return {"text": "".join(seg["text"] for seg in segments), "segments": segments, "language": kw.get("language")}


def download_audio(video: dict, audio_dir: Path) -> tuple[Path, float | None]:
    opts = {"format": "bestaudio/best", "outtmpl": str(audio_dir / "%(id)s.%(ext)s"),
            "quiet": True, "noprogress": False}  # keep the download progress bar
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video["url"], download=True)
    return Path(ydl.prepare_filename(info)), info.get("duration")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--out", type=Path, default=Path("transcripts"))
    p.add_argument("--language", default=None, help="e.g. hi, en; default auto-detect")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--words", action="store_true", help="per-word timestamps in the .json (about 2x slower)")
    p.add_argument("--chunk-min", type=float, default=10, help="audio decoded per pass; lower = less RAM")
    a = p.parse_args()

    audio_dir = a.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    videos = list_videos(a.url)
    for i, v in enumerate(videos, 1):
        txt = a.out / f"{v['id']}.txt"
        if txt.exists():  # resumable: never redo a finished video
            print(f"[{i}/{len(videos)}] skip {v['id']} (done)")
            continue
        print(f"[{i}/{len(videos)}] {v['id']} {v['title']}")
        try:
            audio, duration = download_audio(v, audio_dir)
            result = transcribe_chunked(
                audio, a.chunk_min * 60, duration, path_or_hf_repo=a.model, language=a.language,
                word_timestamps=a.words,  # off by default: doubles runtime; segment times are already ~2 s apart
                condition_on_previous_text=False,  # avoids repetition loops on long lectures
                verbose=False,  # False = tqdm progress bar (None = silent, True = prints every line)
            )
            data = json.dumps({"url": v["url"], "title": v["title"], **result}, ensure_ascii=False, default=float)
            (a.out / f"{v['id']}.json").write_text(data, encoding="utf-8")
            tmp = txt.with_suffix(".txt.tmp")  # .txt is the "done" marker, so it must appear only when complete
            tmp.write_text(render(v["url"], v["title"], result["segments"]), encoding="utf-8")
            os.replace(tmp, txt)
            audio.unlink()
        except Exception as e:  # one bad video must not kill a playlist run
            print(f"  FAILED {v['id']}: {e}")
            continue
        print(f"  -> {txt}")


if __name__ == "__main__":
    main()
