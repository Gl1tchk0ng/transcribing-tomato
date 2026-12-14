"""Language-routed harness: Hindi/English (Hinglish) windows -> Apex; any other language -> turbo in that language.

whisper-tiny picks each window's language; each window is then encoded once, by its lane's model.
Used by compare.py --modes routed. See docs/adr/0003.
"""
import time

from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.tokenizer import get_tokenizer

from compare import detect, encode, mels, segments_from_tokens

HINGLISH = {"hi", "en"}  # Apex handles code-switched Hindi-English itself; per-window en routing translates (ADR 0003)


def lane_of(probs: dict) -> str:
    """'apex' for Hindi/English windows, else the detected language code (decoded by turbo)."""
    lang = max(probs, key=probs.get)
    return "apex" if lang in HINGLISH else lang


def run_routed(lid, apex, turbo, audio, wins, batch: int):
    t0 = time.time()
    lanes = [lane_of(p) for p in detect(lid, encode(lid, mels(lid, audio, wins), batch), batch)]
    print("  lane per window: " + " ".join(lanes), flush=True)
    lines = []
    for lane in sorted(set(lanes)):
        model, lang = (apex, "hi") if lane == "apex" else (turbo, lane)
        idx = [i for i, x in enumerate(lanes) if x == lane]
        feats = encode(model, mels(model, audio, [wins[i] for i in idx]), batch)
        tok = get_tokenizer(model.is_multilingual, num_languages=model.num_languages, language=lang, task="transcribe")
        opts = DecodingOptions(language=lang, task="transcribe", temperature=0.0, fp16=True)
        for j in range(0, len(idx), batch):
            part = idx[j:j + batch]
            res = decode(model, feats[j:j + batch], opts)
            for i, r in zip(part, res if isinstance(res, list) else [res]):
                if r.compression_ratio > 2.4:
                    lines.append((wins[i][0], lang, "[unclear audio]"))
                    continue
                lines += [(s, lang, x) for s, x in segments_from_tokens(r.tokens, tok, wins[i][0])]
    return time.time() - t0, sorted(lines)
