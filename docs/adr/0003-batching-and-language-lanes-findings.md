# ADR 0003: Batching and per-language lanes: findings from compare.py

- Status: Accepted (findings). Pipeline changes proposed below, not yet built.
- Date: 2026-12-12
- Evidence: `comparisons/fzbXbkBaXPc_2190/report.md` (clip 36:30–41:30, chosen as the slot with the most language switches)

## Findings
1. **Batching gives no speedup on an M1 8 GB.** Batch 1, 4 and 8 took 66.5, 67.2 and 69.6 s for 300 s of audio. The GPU is already saturated at batch 1 with large-v3-turbo. **Drop batching** on this class of machine. `compare.py --batches` can re-test it on bigger GPUs.
2. **Pause-cut single-pass decoding is about 2.5× faster than `mlx_whisper.transcribe()`** (about 4.5–5.4× vs 1.8× realtime). Part of that gain comes from skipping temperature fallback. The cost is that 3 of 12 windows in forced-hi mode came out as repetition loops (`[unclear audio]`), and each one loses up to 30 s of speech.
3. **Forcing or routing a Hinglish window to `en` makes Whisper translate, not transcribe.**
   - "जो जादा दूध देने वाले…" became "I can choose my mom the most of the blood" (milk became blood).
   - That breaks the "exact transcript" requirement. It is only correct for stretches that really are English, such as NCERT read aloud: "We must, however, recognize that though our ancestors knew about the inheritance…" scored an English share of about 0.95.
4. **Whisper's per-window English share is a continuum** (0.03–0.95 in this slot), not a clean switch. A 0.5 threshold routes Hinglish windows to the translating `en` lane.

## Proposed pipeline changes
- Default language `hi`. Hinglish comes out in Devanagari, with English terms transliterated.
- English lane only when the English share is at least 0.9, for read-aloud English.
- Fallback only for failed windows: re-decode a window at temperature 0.2, 0.4 and so on, only when its compression ratio is over 2.4. Clean windows keep the fast path.
- Keep pause-cut windows of 30 s or less.
- No batching.

## Follow-up tests (same clip 36:30–41:30)
**Silero VAD vs ffmpeg silencedetect:** no material difference.
- The lecture is almost continuous speech: Silero skipped only 6 s of 300.
- The same 3 windows looped under both methods, so the loops come from the audio, not from silence.
- Decision: keep ffmpeg (no torch dependency). `--vad silero` stays available.

**Two-model routed harness** (`routed.py`): whisper-tiny for language id, en share ≥ 0.9 goes to turbo, everything else to `knownsense/whisper-hindi-apex-mlx`.
- 48.1 s (6.2× realtime), against 61.2 s for turbo forced to hi.
- **0 loop windows vs 3.** It recovered the windows that turbo lost.
- English read-aloud came out verbatim ("We must however recognize that though our ancestors knew…"), and terms came out right ("mono hybrid cross, di hybrid cross and test cross").
- The tiny model routed **no** window to the en lane, and Apex handled the English stretches itself. So the second model added nothing on this clip.
- **Regression:** Apex emits no timestamp tokens, so there is only one timestamp per ~25–30 s window.
- Output is Roman Hinglish, with transliteration ambiguity ("beach" for बीच, "mandal" for Mendel).

### Follow-up 2026-12-13: routing on an English-heavy section (46:30–51:30)
- tiny LID: en share ≤0.28 → all 12 windows to Apex, 54.7 s, 0 unclear. Turbo forced-hi: 72.8 s, **9/12 windows looped**.
- turbo as LID: 5 windows ≥0.9 → turbo `en` lane, 95.9 s (extra turbo encoder pass). Those windows were Hinglish, and the
  en lane **translated** them ("Kyon us samay mandal ko success nahin mil pai?" → "Why did Mendel not get success?",
  "tin pharishhte" → "three species").
- Decision: per-window routing to an English lane is harmful for Hinglish lectures. Single model (Apex) + MMS alignment.
  Language choice, if ever needed, is per video/channel, not per window.
- Removed tiny LID and `routed.py`; `compare.py --modes apex` runs Apex alone. Same transcripts as routed, 48.1→48.0 s
  (36:30 clip) and 54.7→48.5 s (46:30 clip).
- 2026-12-14: `routed.py` restored with a new rule: Hindi/English windows -> Apex, any other detected language ->
  turbo in that language (groundwork for other regional languages; untested on non-Hindi audio).
