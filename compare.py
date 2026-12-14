"""Comparative analysis on any YouTube video: batched decoding speed + language modes.

Usage: uv run python compare.py <youtube-url> [--start SEC] [--dur 300] [--batches 1,4,8]

Without --start it scans the whole video's per-window language and picks the slot with the most
hi<->en switches. Writes comparisons/<id>_<start>/report.md plus one transcript per mode.
See docs/adr/0003.
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.decoding import DecodingOptions, decode, detect_language
from mlx_whisper.tokenizer import get_tokenizer
from mlx_whisper.transcribe import ModelHolder

from transcribe import MODEL, SR, download_audio, list_videos, load_chunk, ts

WIN = 30.0  # Whisper's fixed input window, seconds


def silence_cuts(audio: np.ndarray) -> list[float]:
    """Midpoints of pauses (ffmpeg silencedetect), in seconds from the clip start."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-af", "silencedetect=noise=-30dB:d=0.3", "-f", "null", "-"],
                       input=audio.tobytes(), capture_output=True)
    s = [max(0.0, float(x)) for x in re.findall(r"silence_start: (-?[\d.]+)", p.stderr.decode())]
    e = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", p.stderr.decode())]
    return [(a + b) / 2 for a, b in zip(s, e)]


def windows(total: float, cuts: list[float], min_len: float = 5.0, max_len: float = WIN) -> list[tuple[float, float]]:
    """Greedy <=max_len windows ending at the last pause that fits; hard cut at max_len if there is none."""
    out, cur = [], 0.0
    while total - cur > 0.5:
        fit = [c for c in cuts if cur + min_len < c <= cur + max_len]
        end = min(fit[-1] if fit else cur + max_len, total)
        out.append((cur, end))
        cur = end
    return out


def silero_windows(audio: np.ndarray) -> list[tuple[float, float]]:
    """Silero VAD speech spans (split at pauses when >30 s), merged into <=30 s windows; silence is skipped."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    spans = get_speech_timestamps(torch.from_numpy(audio), load_silero_vad(onnx=True), sampling_rate=SR,
                                  max_speech_duration_s=WIN - 1, speech_pad_ms=200, return_seconds=True)
    return merge_spans([(x["start"], x["end"]) for x in spans])


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """WhisperX-style cut & merge: join consecutive speech spans while the window stays <=30 s."""
    out = []
    for a, b in spans:
        if out and b - out[-1][0] <= WIN:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def segments_from_tokens(tokens: list[int], tok, offset: float) -> list[tuple[float, str]]:
    """Split Whisper output at its timestamp tokens -> (absolute start, text)."""
    out, buf, start = [], [], 0.0
    for t in tokens:
        if t >= tok.timestamp_begin:
            if buf:
                out.append((offset + start, tok.decode(buf).strip()))
                buf = []
            start = (t - tok.timestamp_begin) * 0.02
        else:
            buf.append(t)
    if buf:
        out.append((offset + start, tok.decode(buf).strip()))
    return [(s, x) for s, x in out if x]


def mels(model, audio: np.ndarray, wins) -> mx.array:
    return mx.stack([pad_or_trim(log_mel_spectrogram(audio[int(a * SR):int(b * SR)], model.dims.n_mels,
                                                     padding=N_SAMPLES), N_FRAMES, axis=-2) for a, b in wins])


def encode(model, mel: mx.array, batch: int) -> mx.array:
    feats = [model.encoder(mel[i:i + batch].astype(mx.float16)) for i in range(0, len(mel), batch)]
    for f in feats:
        mx.eval(f)
    return mx.concatenate(feats)


def detect(model, feats: mx.array, batch: int) -> list[dict]:
    probs = []
    for i in range(0, len(feats), batch):
        probs += detect_language(model, feats[i:i + batch])[1]
    return probs


def run_mode(model, audio, wins, mode: str, batch: int) -> tuple[float, list[tuple[float, str, str]]]:
    """mode: 'hi' | 'en' force one language; 'mixed' = per-window language id, one lane per language."""
    t0 = time.time()
    feats = encode(model, mels(model, audio, wins), batch)
    langs = [mode] * len(wins)
    if mode == "mixed":
        langs = [max(("hi", "en"), key=lambda k: p.get(k, 0)) for p in detect(model, feats, batch)]
    lines = []
    for lang in sorted(set(langs)):  # one lane per language, same single model
        idx = [i for i, x in enumerate(langs) if x == lang]
        tok = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=lang, task="transcribe")
        opts = DecodingOptions(language=lang, temperature=0.0, fp16=True)
        for j in range(0, len(idx), batch):
            part = idx[j:j + batch]
            res = decode(model, feats[mx.array(part)], opts)
            for i, r in zip(part, res if isinstance(res, list) else [res]):
                if r.compression_ratio > 2.4:  # repetition loop: one marker for the window
                    lines.append((wins[i][0], lang, "[unclear audio]"))
                    continue
                lines += [(s, lang, x) for s, x in segments_from_tokens(r.tokens, tok, wins[i][0])]
    return time.time() - t0, sorted(lines)


def pick_slot(model, path: Path, total: float, dur: float, batch: int) -> tuple[float, list[str]]:
    """Language per 30 s window over the whole video; slot with most hi<->en flips (ties: most English)."""
    timeline = []
    for start in np.arange(0, total, 600):  # 10-min decode chunks keep RAM flat
        audio = load_chunk(path, float(start), 600)
        wins = [(a, min(a + WIN, len(audio) / SR)) for a in np.arange(0, len(audio) / SR - 1, WIN)]
        if not wins:  # last chunk under 1 s
            continue
        for p in detect(model, encode(model, mels(model, audio, wins), batch), batch):
            timeline.append(p.get("en", 0) / max(p.get("en", 0) + p.get("hi", 0), 1e-9))
        print(f"  language scan {ts(min(start + 600, total))} / {ts(total)}", flush=True)
    n = int(dur // WIN)
    best = max(range(max(1, len(timeline) - n + 1)), key=lambda i: (
        sum((a > .5) != (b > .5) for a, b in zip(timeline[i:i + n], timeline[i + 1:i + n])), sum(timeline[i:i + n])))
    lane = ["en" if x > .5 else "hi" for x in timeline]
    return best * WIN, [f"{ts(i * WIN)} {l} (en share {x:.2f})" for i, (l, x) in enumerate(zip(lane, timeline))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--start", type=float, default=None, help="clip start (s); default: auto-pick a language-switch slot")
    p.add_argument("--dur", type=float, default=300)
    p.add_argument("--batches", default="1,4,8", help="batch sizes to time (forced-hi mode)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--vad", choices=["ffmpeg", "silero"], default="ffmpeg", help="how windows are cut")
    p.add_argument("--modes", default="mixed,en,hi", help="language modes to compare; 'apex' = Hinglish fine-tune; 'routed' = apex for hi/en, turbo for other languages")
    p.add_argument("--apex-model", default="knownsense/whisper-hindi-apex-mlx")
    p.add_argument("--lid-model", default="mlx-community/whisper-tiny", help="language-id model for 'routed'")
    p.add_argument("--out", type=Path, default=Path("comparisons"))
    a = p.parse_args()
    batches = [int(b) for b in a.batches.split(",")]

    v = list_videos(a.url)[0]
    a.out.mkdir(parents=True, exist_ok=True)
    path, total = download_audio(v, Path("transcripts/audio"))  # shared with transcribe.py: no re-download
    assert total, "yt-dlp gave no duration for this video"
    model = ModelHolder.get_model(a.model, mx.float16)
    timeline = []
    if a.start is None:
        a.start, timeline = pick_slot(model, path, total, a.dur, max(batches))
    audio = load_chunk(path, a.start, a.dur)
    clip = len(audio) / SR
    wins = silero_windows(audio) if a.vad == "silero" else windows(clip, silence_cuts(audio))
    if not wins:
        raise SystemExit(f"no speech found in {ts(a.start)}-{ts(a.start + clip)}; try another --start")
    speech = sum(b - x for x, b in wins)
    out = a.out / f"{v['id']}_{int(a.start)}_{a.vad}"
    out.mkdir(exist_ok=True)
    rep = [f"# Comparison: {v['title']}", "", v["url"], "",
           f"Clip {ts(a.start)}–{ts(a.start + clip)} ({clip:.0f} s), {len(wins)} pause-cut windows "
           f"(avg {speech / len(wins):.1f} s, {speech:.0f} s decoded), VAD `{a.vad}`, model `{a.model}`", "", "## Batch speed (forced hi)", "",
           "| batch | time | × realtime |", "|---|---|---|"]
    for b in batches:
        secs, _ = run_mode(model, audio, wins, "hi", b)
        rep.append(f"| {b} | {secs:.1f} s | {clip / secs:.2f}× |")
        print(f"  batch {b}: {secs:.1f}s", flush=True)
    rep += ["", f"## Language modes (batch {max(batches)})", "", "| mode | time | × realtime | lines hi/en | unclear windows |", "|---|---|---|---|---|"]
    results = {}
    for mode in a.modes.split(","):
        if mode == "routed":
            from mlx_whisper.load_models import load_model
            from routed import run_routed
            secs, lines = run_routed(load_model(a.lid_model, mx.float16), load_model(a.apex_model, mx.float16),
                                     model, audio, wins, max(batches))
        elif mode == "apex":  # single model, no language routing: see ADR 0003 follow-up
            secs, lines = run_mode(ModelHolder.get_model(a.apex_model, mx.float16), audio, wins, "hi", max(batches))
        else:
            secs, lines = run_mode(model, audio, wins, mode, max(batches))
        results[mode] = lines
        n_en = sum(1 for _, l, _ in lines if l == "en")
        n_bad = sum(1 for _, _, x in lines if x == "[unclear audio]")
        rep.append(f"| {mode} | {secs:.1f} s | {clip / secs:.2f}× | {len(lines) - n_en}/{n_en} | {n_bad} |")
        (out / f"{mode}.txt").write_text(v["url"] + "\n" + "\n".join(
            f"[{ts(a.start + s)}] ({l}) {x}" for s, l, x in lines) + "\n", encoding="utf-8")
        print(f"  mode {mode}: {secs:.1f}s", flush=True)
    rep += ["", "## Side by side (first 12 lines per mode)", ""]
    for mode, lines in results.items():
        rep += [f"### {mode}", ""] + [f"- `{ts(a.start + s)}` ({l}) {x}" for s, l, x in lines[:12]] + [""]
    if timeline:
        rep += ["## Whole-video language timeline (per 30 s window)", "", "```", *timeline, "```"]
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"-> {out / 'report.md'}")


if __name__ == "__main__":
    main()
