"""``LatencySnapshot``: one turn's timings, its log line and the summaries built from it."""

from __future__ import annotations

from fish_audio_suite_voice.session.latency import LatencySnapshot


def test_the_timing_line_names_only_the_known_times() -> None:
    assert "first_audio=850ms" in LatencySnapshot(first_audio_ms=850).log_line()
    line = LatencySnapshot(tts_first_audio_ms=12.4).log_line()
    assert "tts_first_audio=12ms" in line
    assert "asr=" not in line
    heard = LatencySnapshot(asr_ms=40).log_line()
    assert "asr=40ms" in heard
    assert "trace=" not in line
    traced = LatencySnapshot(
        tts_first_audio_ms=12.4, trace_id="4bf92f3577b34da6a3ce929d0e0e4736"
    ).log_line()
    assert "trace=4bf92f3577b34da6a3ce929d0e0e4736" in traced


def test_the_wait_after_the_last_word_adds_the_silence_to_the_first_audio() -> None:
    snapshot = LatencySnapshot(first_audio_ms=900, end_wait_ms=360)
    assert snapshot.since_stop_ms == 1260
    assert "end_wait=360ms" in snapshot.log_line()
    assert LatencySnapshot(first_audio_ms=900).since_stop_ms is None  # not from speech
    assert LatencySnapshot(end_wait_ms=360).since_stop_ms is None  # no sound was heard


def test_the_turn_gap_counts_the_speaker_buffer_and_a_streamed_turn_has_one() -> None:
    # The first audio waits in the device buffer before it is heard.
    heard = LatencySnapshot(first_audio_ms=900, end_wait_ms=360, output_ms=45)
    assert heard.since_stop_ms == 1305
    # A streaming recogniser ends the turn itself: its wait is in first_audio_ms already.
    streamed = LatencySnapshot(first_audio_ms=700, end_wait_ms=0.0, output_ms=45)
    assert streamed.since_stop_ms == 745
    assert "since_stop=745ms" in streamed.log_line()


def test_the_timing_line_reports_the_first_chunk_and_the_speculation_lead() -> None:
    line = LatencySnapshot(first_chunk_chars=58, speculation_lead_ms=212.4).log_line()
    assert "first_chunk=58chars" in line
    assert "speculation_lead=212ms" in line
    plain = LatencySnapshot(asr_ms=40).log_line()
    assert "first_chunk" not in plain
    assert "speculation_lead" not in plain


def test_latency_snapshot_log_line_names_every_time() -> None:
    line = LatencySnapshot(
        asr_ms=1.0,
        llm_first_token_ms=2.0,
        tts_first_text_ms=3.0,
        tts_first_audio_ms=4.0,
        voice_to_voice_ms=5.0,
        trace_id="t",
        first_audio_ms=6.0,
    ).log_line()
    assert line == (
        "[timing asr=1ms llm_first_token=2ms tts_first_text=3ms tts_first_audio=4ms"
        " first_audio=6ms voice_to_voice=5ms trace=t]"
    )
