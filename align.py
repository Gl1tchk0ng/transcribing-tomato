"""Word timestamps for Roman-script text via CTC forced alignment (torchaudio MMS_FA).

The Hinglish fine-tune (Apex) emits no timestamp tokens; this restores per-word times.
Experiment: uv run python align.py <url> --start 2190 --dur 300  (A: 10 s windows vs B: 30 s + align)
See docs/adr/0003.
"""
import argparse
import difflib
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as F
from torchaudio.pipelines import MMS_FA

from transcribe import SR, download_audio, list_videos, load_chunk, ts


def norm(word: str) -> str:
    """MMS_FA vocabulary is a-z and '; anything else (digits, Devanagari) aligns as the star token."""
    return re.sub(r"[^a-z']", "", word.lower()) or "*"


def align_words(model, audio: np.ndarray, wins, texts: list[str]) -> list[tuple[float, float, str, float]]:
    """(start, end, word, score) per word, absolute seconds; one CTC alignment per window."""
    dic = MMS_FA.get_dict()
    out = []
    for (a, b), text in zip(wins, texts):
        words = text.split()
        if not words:
            continue
        if text == "[unclear audio]":  # loop marker, not speech: keep it once, spanning the window
            out.append((a, b, text, 0.0))
            continue
        wav = torch.from_numpy(audio[int(a * SR):int(b * SR)]).unsqueeze(0)
        with torch.inference_mode():
            emission, _ = model(wav)
        tokens = [dic[c] for w in words for c in norm(w)]
        repeats = sum(x == y for x, y in zip(tokens, tokens[1:]))  # CTC needs a blank between repeated letters
        if len(tokens) + repeats > emission.size(1):  # more than the 20 ms frames: text can't fit this audio
            out += [(a, b, w, 0.0) for w in words]
            continue
        ali, scores = F.forced_align(emission, torch.tensor([tokens], dtype=torch.int32), blank=0)
        spans = F.merge_tokens(ali[0], scores[0].exp())
        sec = wav.size(1) / emission.size(1) / SR
        i = 0
        for w in words:
            n = len(norm(w))
            ws = spans[i:i + n]
            i += n
            out.append((a + ws[0].start * sec, a + ws[-1].end * sec, w,
                        sum(s.score * len(s) for s in ws) / sum(len(s) for s in ws)))
    return out


def to_lines(words, max_words: int = 30) -> list[tuple[float, float, str]]:
    """Group words into lines: break after . ? ! or at max_words. Line start = its first word's start."""
    lines, cur = [], []
    for w in words:
        cur.append(w)
        if w[2][-1] in ".?!" or len(cur) >= max_words:
            lines.append((cur[0][0], cur[-1][1], " ".join(x[2] for x in cur)))
            cur = []
    if cur:
        lines.append((cur[0][0], cur[-1][1], " ".join(x[2] for x in cur)))
    return lines


def apex_texts(model, audio, wins, batch=1) -> list[str]:
    from mlx_whisper.decoding import DecodingOptions, decode
    from mlx_whisper.tokenizer import get_tokenizer

    from compare import encode, mels
    tok = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language="hi", task="transcribe")
    opts = DecodingOptions(language="hi", temperature=0.0, fp16=True)
    feats = encode(model, mels(model, audio, wins), batch)
    out = []
    for i in range(len(wins)):
        r = decode(model, feats[i:i + 1], opts)
        r = r[0] if isinstance(r, list) else r
        out.append("[unclear audio]" if r.compression_ratio > 2.4 else
                   tok.decode([t for t in r.tokens if t < tok.timestamp_begin]).strip())
    return out


def similarity(x: str, y: str) -> float:
    a, b = [norm(w) for w in x.split()], [norm(w) for w in y.split()]
    return difflib.SequenceMatcher(None, a, b).ratio()


def main() -> None:
    import mlx.core as mx
    from mlx_whisper.load_models import load_model

    from compare import silence_cuts, windows
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--dur", type=float, default=300)
    p.add_argument("--model", default="knownsense/whisper-hindi-apex-mlx")
    p.add_argument("--checks", type=int, default=10, help="lines re-transcribed to verify alignment")
    p.add_argument("--out", type=Path, default=Path("comparisons/align"))
    a = p.parse_args()

    v = list_videos(a.url)[0]
    path, _ = download_audio(v, Path("transcripts/audio"))
    audio = load_chunk(path, a.start, a.dur)
    clip, cuts = len(audio) / SR, silence_cuts(audio)
    apex = load_model(a.model, mx.float16)
    apex_texts(apex, audio, windows(clip, cuts)[:1])  # warm-up so neither option pays first-call cost

    t0 = time.time()
    wins10 = windows(clip, cuts, min_len=3, max_len=10)
    texts10 = apex_texts(apex, audio, wins10)
    t_a = time.time() - t0

    t0 = time.time()
    wins30 = windows(clip, cuts)
    texts30 = apex_texts(apex, audio, wins30)
    t_dec = time.time() - t0
    t0 = time.time()
    mms = MMS_FA.get_model()
    t_load = time.time() - t0
    t0 = time.time()
    words = align_words(mms, audio, wins30, texts30)
    t_ali = time.time() - t0
    lines = to_lines(words)

    # Verify: re-transcribe each line's own audio slice; aligned text should match it, a 3 s-shifted slice less so.
    random.seed(0)
    pick = sorted(random.sample(range(len(lines)), min(a.checks, len(lines))))
    rows = []
    for i in pick:
        s, e, text = lines[i]
        here = apex_texts(apex, audio, [(s, e)])[0]
        shifted = apex_texts(apex, audio, [(s + 3, min(e + 3, clip))])[0]
        rows.append((s, e, similarity(text, here), similarity(text, shifted), text, here))

    out = a.out / f"{v['id']}_{int(a.start)}"
    out.mkdir(parents=True, exist_ok=True)
    head = v["url"] + "\n"
    (out / "A_10s_windows.txt").write_text(head + "\n".join(
        f"[{ts(a.start + s)}] {x}" for (s, _), x in zip(wins10, texts10)) + "\n", encoding="utf-8")
    (out / "B_aligned.txt").write_text(head + "\n".join(
        f"[{ts(a.start + s)}] {x}" for s, _, x in lines) + "\n", encoding="utf-8")
    low = sum(1 for w in words if w[3] < 0.3)
    rep = [f"# Timestamp options for Apex: {v['title']}", "", v["url"], "",
           f"Clip {ts(a.start)}–{ts(a.start + clip)} ({clip:.0f} s), model `{a.model}`", "",
           "| option | decode | align | total | × realtime | timestamps | avg gap |", "|---|---|---|---|---|---|---|",
           f"| A: 10 s windows | {t_a:.1f} s | – | {t_a:.1f} s | {clip / t_a:.2f}× | {len(wins10)} | {clip / len(wins10):.1f} s |",
           f"| B: 30 s + MMS align | {t_dec:.1f} s | {t_ali:.1f} s (+{t_load:.1f} s load) | {t_dec + t_ali:.1f} s | "
           f"{clip / (t_dec + t_ali):.2f}× | {len(lines)} lines / {len(words)} words | {clip / len(lines):.1f} s |", "",
           f"B: {low}/{len(words)} words with alignment score < 0.3.", "",
           "## Alignment check (line text vs Apex re-transcribing that line's own slice, and the slice shifted +3 s)", "",
           "| line | own slice | shifted +3 s | aligned text | re-transcribed |", "|---|---|---|---|---|"]
    rep += [f"| {ts(a.start + s)}–{ts(a.start + e)} | {m:.2f} | {sh:.2f} | {t[:80]} | {h[:80]} |" for s, e, m, sh, t, h in rows]
    rep += ["", f"Mean: own {np.mean([r[2] for r in rows]):.2f}, shifted {np.mean([r[3] for r in rows]):.2f}"]
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep[6:10] + rep[-1:]))
    print(f"-> {out / 'report.md'}")


if __name__ == "__main__":
    main()
