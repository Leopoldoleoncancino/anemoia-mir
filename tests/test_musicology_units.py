"""Fast unit tests for musicological formulas, City Pop progressions, and varispeed math."""

from __future__ import annotations

import numpy as np

from anemoia_mir.alignment.pitch_tempo_shift import evaluate_varispeed_coupling
from anemoia_mir.syntax.harmony_chords import (
    ChordEvent,
    KeyEstimate,
    _detect_city_pop_patterns,
)
from anemoia_mir.syntax.rhythm_beats import BeatGrid, format_bar_beat_span


def test_varispeed_coupling_exact_and_decoupled() -> None:
    # 0.80x tape slowdown -> 1200 * log2(0.80) = -386.31 cents
    coupled, err = evaluate_varispeed_coupling(0.80, -386.0)
    assert coupled is True
    assert err < 2.0

    # Digital time-stretch (0.80x tempo, 0 cents pitch shift) -> decoupled!
    coupled_dig, err_dig = evaluate_varispeed_coupling(0.80, 0.0)
    assert coupled_dig is False
    assert err_dig > 350.0


def test_city_pop_royal_road_and_marunouchi_detection() -> None:
    key_a_maj = KeyEstimate(tonic_pc=9, mode="major", label="A major", confidence=0.95)
    # Royal Road in A major: Dmaj7 (2) -> E7 (4) -> C#m7 (1) -> F#m7 (6)
    chords_rr = [
        ChordEvent(0.0, 2.0, "Dmaj7", 2, "maj7", "S"),
        ChordEvent(2.0, 4.0, "E7", 4, "7", "D"),
        ChordEvent(4.0, 6.0, "C#m7", 1, "m7", "D"),
        ChordEvent(6.0, 8.0, "F#m7", 6, "m7", "T"),
    ]
    pats_rr = _detect_city_pop_patterns(chords_rr, key_a_maj)
    assert any("Royal Road" in p for p in pats_rr)

    # Marunouchi in A major: Dmaj7 (2) -> C#7 (1) -> F#m7 (6) -> A7 (9)
    chords_mar = [
        ChordEvent(0.0, 2.0, "Dmaj7", 2, "maj7", "S"),
        ChordEvent(2.0, 4.0, "C#7", 1, "7", "D"),
        ChordEvent(4.0, 6.0, "F#m7", 6, "m7", "T"),
        ChordEvent(6.0, 8.0, "A7", 9, "7", "T"),
    ]
    pats_mar = _detect_city_pop_patterns(chords_mar, key_a_maj)
    assert any("Marunouchi" in p for p in pats_mar)


def test_bar_beat_span_formatting() -> None:
    # 120 BPM -> 0.5 s per beat, 2.0 s per 4/4 bar
    beats = np.arange(0.0, 16.0, 0.5, dtype=np.float32)
    downbeats = beats[::4]
    grid = BeatGrid(bpm=120.0, beat_times=beats, downbeat_times=downbeats, beats_per_bar=4, backend_used="librosa")
    # Bar 1 beat 1 (0.0s) to Bar 3 beat 1 (4.0s)
    assert format_bar_beat_span(0.0, 4.0, grid) == "1.1-3.1"
    # Bar 2 beat 3 (3.0s) to Bar 4 beat 2 (6.5s)
    assert format_bar_beat_span(3.0, 6.5, grid) == "2.3-4.2"
