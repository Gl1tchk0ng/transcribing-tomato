from transcribe import render, ts


def test_ts():
    assert ts(0) == "00:00:00"
    assert ts(3723.9) == "01:02:03"
    assert ts(9483) == "02:38:03"


def test_render_link_first_and_skips_blank_segments():
    out = render("https://www.youtube.com/watch?v=x", "T", [
        {"start": 5.2, "text": " hello "},
        {"start": 7.0, "text": "  "},
        {"start": 65.0, "text": "world"},
    ])
    assert out.splitlines() == [
        "https://www.youtube.com/watch?v=x", "T", "",
        "[00:00:05] hello", "[00:01:05] world",
    ]


def test_chunking_offsets_and_redoes_cut_segment(monkeypatch):
    import numpy as np
    import transcribe as t

    total = 25.0  # seconds of fake audio, chunked at 10 s
    calls = []
    monkeypatch.setattr(t, "load_chunk",
                        lambda path, start, dur: np.zeros(int(max(0, min(dur, total - start)) * t.SR), np.float32))

    def fake(audio, **kw):
        calls.append(audio.size / t.SR)
        n = audio.size / t.SR
        return {"language": "hi", "segments": [
            {"start": 0.0, "end": n / 2, "text": " a", "words": [{"start": 0.0, "end": 1.0}]},
            {"start": n / 2, "end": n, "text": " b", "words": []},
        ]}
    monkeypatch.setattr(t.mlx_whisper, "transcribe", fake)

    r = t.transcribe_chunked("x", 10, total)
    starts = [s["start"] for s in r["segments"]]
    # chunk1 [0,10): keep 0, drop cut seg at 5 -> chunk2 [5,15): keep 5, drop 10 -> chunk3 [10,20) -> chunk4 [15,25) -> chunk5 [20,25) partial: keep both
    assert starts == [0, 5, 10, 15, 20, 22.5]
    assert r["segments"][1]["words"][0]["start"] == 5  # word timestamps shifted too
    assert [s["id"] for s in r["segments"]] == list(range(6))
    assert calls[-1] == 5.0


def test_render_marks_repetition_loops_unclear():
    out = render("u", "t", [{"start": 0, "text": "4,4,4,4,4,4", "compression_ratio": 9.0},
                            {"start": 30, "text": "ok", "compression_ratio": 1.2}])
    assert out.splitlines()[3:] == ["[00:00:00] [unclear audio]", "[00:00:30] ok"]


def _fake_audio(monkeypatch, t, total):
    import numpy as np
    monkeypatch.setattr(t, "load_chunk",
                        lambda path, start, dur: np.zeros(int(max(0, min(dur, total - start)) * t.SR), np.float32))


def test_chunking_locks_detected_language(monkeypatch):
    import transcribe as t
    _fake_audio(monkeypatch, t, 25.0)
    seen = []

    def fake(audio, **kw):
        seen.append(kw.get("language"))
        return {"language": "hi" if not seen[1:] else "en", "segments": []}
    monkeypatch.setattr(t.mlx_whisper, "transcribe", fake)
    r = t.transcribe_chunked("x", 10, language=None)
    assert seen == [None, "hi", "hi"] and r["language"] == "hi"


def test_chunking_never_skips_past_chunk_end(monkeypatch):
    import transcribe as t
    _fake_audio(monkeypatch, t, 25.0)
    starts = []

    def fake(audio, **kw):
        # hallucinated last segment claims to start beyond the 10 s chunk
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "a"}, {"start": 12.0, "end": 13.0, "text": "b"}]}
    monkeypatch.setattr(t, "load_chunk", lambda p, s, d, _o=t.load_chunk: (starts.append(s), _o(p, s, d))[1])
    monkeypatch.setattr(t.mlx_whisper, "transcribe", fake)
    t.transcribe_chunked("x", 10)
    assert starts[:3] == [0.0, 10.0, 20.0]  # fixed 10 s steps, no gap


def test_chunking_keeps_dropped_segment_at_very_end(monkeypatch):
    import transcribe as t
    _fake_audio(monkeypatch, t, 10.3)  # leaves 0.3 s after the dropped segment's restart point

    def fake(audio, **kw):
        return {"segments": [{"start": 0.0, "end": 5.0, "text": "a"}, {"start": 9.9, "end": 10.0, "text": "end"}]}
    monkeypatch.setattr(t.mlx_whisper, "transcribe", fake)
    r = t.transcribe_chunked("x", 10)
    assert [s["text"] for s in r["segments"]][-1] == "end"


def test_compare_windows_cut_at_pauses_max_30s():
    from compare import windows
    w = windows(70.0, [12.0, 28.0, 41.0, 69.0])
    assert w == [(0.0, 28.0), (28.0, 41.0), (41.0, 69.0), (69.0, 70.0)]
    assert windows(65.0, []) == [(0.0, 30.0), (30.0, 60.0), (60.0, 65.0)]  # no pauses: hard 30 s cuts


def test_compare_segments_from_timestamp_tokens():
    from compare import segments_from_tokens

    class Tok:
        timestamp_begin = 1000
        def decode(self, ids):
            return " ".join(map(str, ids))
    toks = [1000, 1, 2, 1100, 1100, 3, 1150]  # <0.00> 1 2 <2.00><2.00> 3 <3.00>
    assert segments_from_tokens(toks, Tok(), 60.0) == [(60.0, "1 2"), (62.0, "3")]


def test_compare_merge_spans_keeps_windows_under_30s():
    from compare import merge_spans
    assert merge_spans([(0, 10), (12, 25), (26, 40), (41, 45)]) == [(0, 25), (26, 45)]


def test_align_norm_and_lines():
    from align import norm, to_lines
    assert norm("Mendel's,") == "mendel's" and norm("4") == "*" and norm("बीच") == "*"
    words = [(i, i + .5, w, 1.0) for i, w in enumerate("ek do. teen char paanch".split())]
    assert to_lines(words, max_words=2) == [(0, 1.5, "ek do."), (2, 3.5, "teen char"), (4, 4.5, "paanch")]


def test_align_skips_unclear_marker():
    from align import align_words
    assert align_words(None, None, [(0.0, 30.0)], ["[unclear audio]"]) == [(0.0, 30.0, "[unclear audio]", 0.0)]


def test_routed_lane_of():
    from routed import lane_of
    assert lane_of({"hi": .6, "en": .3, "ta": .1}) == "apex"
    assert lane_of({"en": .9, "hi": .1}) == "apex"
    assert lane_of({"ta": .7, "en": .2, "hi": .1}) == "ta"
