"""Real-world stress tests modeling the 3 documented Plastic Love remix archetypes + 5-min song scale."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from anemoia_mir.alignment.cqt_features import extract_cqt_features
from anemoia_mir.alignment.path_sdtw import align_samples_non_monotonic
from anemoia_mir.alignment.pitch_tempo_shift import estimate_continuous_pitch_shift
from anemoia_mir.config import AlignmentConfig, PairSpec, PipelineConfig
from anemoia_mir.io.audio_loader import load_audio
from anemoia_mir.pipeline import analyze_pair
from anemoia_mir.synthetic import (
    _apply_hall_reverb,
    _apply_varispeed,
    generate_plastic_love_synthetic_benchmark,
)


def _add_house_drums_and_sidechain(stereo: np.ndarray, sr: int, bpm: float) -> np.ndarray:
    """Simulates Night Tempo / Future Funk: layered 4/4 house kick + beat-synced sidechain pumping."""
    n = stereo.shape[1]
    t = np.arange(n, dtype=np.float32) / sr
    beat_period = 60.0 / bpm
    phase = (t % beat_period) / beat_period
    # Sidechain ducking envelope: ducks to 0.35 on every kick hit, recovers smoothly
    duck = 0.35 + 0.65 * np.minimum(1.0, phase / 0.35)
    pumped = stereo * duck[np.newaxis, :]

    # Add loud 4/4 house kick on top
    kick_track = np.zeros(n, dtype=np.float32)
    step = int(beat_period * sr)
    k_len = int(0.14 * sr)
    tk = np.arange(k_len, dtype=np.float32) / sr
    kick_wave = np.sin(2 * np.pi * np.cumsum(150.0 * np.exp(-tk * 30.0) + 50.0) / sr) * np.exp(-tk * 20.0) * 0.55
    for pos in range(0, n - k_len, step):
        kick_track[pos : pos + k_len] += kick_wave

    out = pumped + np.vstack([kick_track, kick_track])
    out /= float(np.max(np.abs(out))) + 1e-8
    return (out * 0.88).astype(np.float32)


def test_realworld_archetypes_stress_suite(tmp_path: Path) -> None:
    """
    Tests 3 hard real-world Plastic Love remediation stress cases:
      1. Night Tempo archetype (Future Funk): 6s non-sampled drum intro + +18% speedup (+2.86 st) + heavy 4/4 house drums + sidechain pumping.
      2. Android Apartment / Chopped Vaporwave archetype: 5s non-sampled ambient intro + -14% slowdown (-2.61 st) + rapid 0.45s micro-glitches + chopped verse/chorus.
      3. Extreme Mallsoft / Mikazuki Heavy-FX archetype: -25% slowdown (-4.98 st) + aggressive 1.8 kHz low-pass + RT60=3.0s cavern reverb + FLAC format loading.
    """
    sr = 44100
    base = generate_plastic_love_synthetic_benchmark(tmp_path / "base", sr=sr, bpm=102.0)
    orig_data, _ = sf.read(str(base["original"]), always_2d=True, dtype="float32")
    orig_stereo = orig_data.T  # (2, N), ~37.65 s
    bar_s = (60.0 / 102.0) * 4.0
    rng = np.random.default_rng(123)

    # --- CASE 1: Night Tempo Future Funk (non-sampled drum intro + sidechain + 4/4 kick + 1.18x) ---
    drum_intro = rng.standard_normal((2, int(5.0 * sr))).astype(np.float32) * 0.05
    sample_ff = np.concatenate(
        [
            orig_stereo[:, int(4 * bar_s * sr) : int(8 * bar_s * sr)],
            orig_stereo[:, int(4 * bar_s * sr) : int(8 * bar_s * sr)],
            orig_stereo[:, int(12 * bar_s * sr) : int(16 * bar_s * sr)],
        ],
        axis=1,
    )
    ff_fast = _apply_varispeed(sample_ff, speed_ratio=1.18, sr=sr)
    ff_pumped = _add_house_drums_and_sidechain(ff_fast, sr=sr, bpm=102.0 * 1.18)
    ff_full = np.concatenate([drum_intro, ff_pumped], axis=1)
    p_nt = tmp_path / "night_tempo_archetype.wav"
    sf.write(str(p_nt), ff_full.T, sr, subtype="PCM_24")

    # --- CASE 2: Android Apartment / Chopped + Micro-glitches (-2.61 st / 0.86x + non-sampled intro) ---
    amb_intro = rng.standard_normal((2, int(4.0 * sr))).astype(np.float32) * 0.03
    # Rapid 0.45 s stutter slice repeated 4 times (spans chord change so it's dynamic!)
    stutter_pos = int(8.8 * bar_s * sr)
    stutter = orig_stereo[:, stutter_pos : stutter_pos + int(0.45 * sr)]
    chop_a = orig_stereo[:, int(8 * bar_s * sr) : int(12 * bar_s * sr)]
    aa_raw = np.concatenate([chop_a, stutter, stutter, stutter, stutter, chop_a], axis=1)
    aa_slow = _apply_varispeed(aa_raw, speed_ratio=0.86, sr=sr)
    aa_full = np.concatenate([amb_intro, aa_slow], axis=1)
    p_aa = tmp_path / "android_apartment_archetype.wav"
    sf.write(str(p_aa), aa_full.T, sr, subtype="PCM_24")

    # --- CASE 3: Extreme Mallsoft (0.75x = -4.98 st, 1.8 kHz low-pass, RT60=3.0s, FLAC input!) ---
    ms_slice = orig_stereo[:, int(8 * bar_s * sr) : int(12 * bar_s * sr)]
    ms_raw = np.concatenate([ms_slice, ms_slice, ms_slice], axis=1)
    ms_slow = _apply_varispeed(ms_raw, speed_ratio=0.75, sr=sr)
    sos_lp = butter(4, 1800.0, btype="lowpass", fs=sr, output="sos")
    ms_lp = np.vstack([sosfilt(sos_lp, ms_slow[0]), sosfilt(sos_lp, ms_slow[1])]).astype(np.float32)
    ms_rev = _apply_hall_reverb(ms_lp, sr=sr, rt60_sec=3.0, wet=0.60, seed=99)
    ms_rev /= float(np.max(np.abs(ms_rev))) + 1e-8
    p_ms = tmp_path / "mallsoft_extreme.flac"
    sf.write(str(p_ms), (ms_rev * 0.85).T, sr, format="FLAC")

    cfg = PipelineConfig()
    cfg.cache.enabled = False
    cfg.reporting.export_formats = ["json"]  # Fast stress run

    # Run & assert Case 1 (Night Tempo)
    rep_nt = analyze_pair(
        PairSpec(pair_id="stress_night_tempo", original_path=base["original"], remediation_path=p_nt, subgenre_tag="future_funk"),
        out_dir=tmp_path / "out_nt",
        config=cfg,
        mode="mvp",
    )
    assert abs(rep_nt.global_remediation.pitch_shift_semitones - 2.86) <= 0.35
    assert 1.12 <= rep_nt.global_remediation.tempo_ratio <= 1.24
    # Non-sampled drum intro should NOT be spuriously matched -> first segment starts >= 3.5s
    assert rep_nt.alignment_segments[0].vw_start_sec >= 3.5

    # Run & assert Case 2 (Android Apartment + micro-glitches)
    rep_aa = analyze_pair(
        PairSpec(pair_id="stress_android_apt", original_path=base["original"], remediation_path=p_aa, subgenre_tag="classic_vaporwave"),
        out_dir=tmp_path / "out_aa",
        config=cfg,
        mode="mvp",
    )
    assert abs(rep_aa.global_remediation.pitch_shift_semitones - (-2.61)) <= 0.35
    assert 0.80 <= rep_aa.global_remediation.tempo_ratio <= 0.92
    assert rep_aa.meyer_expectation.structure_and_rhythm.micro_glitches_count >= 1

    # Run & assert Case 3 (Extreme Mallsoft + FLAC)
    rep_ms = analyze_pair(
        PairSpec(pair_id="stress_mallsoft_flac", original_path=base["original"], remediation_path=p_ms, subgenre_tag="mallsoft"),
        out_dir=tmp_path / "out_ms",
        config=cfg,
        mode="mvp",
    )
    assert abs(rep_ms.global_remediation.pitch_shift_semitones - (-4.98)) <= 0.45
    assert 0.70 <= rep_ms.global_remediation.tempo_ratio <= 0.81
    assert rep_ms.timbre_degradation.spectral_centroid_delta_pct <= -45.0
    assert rep_ms.affective_profile.meyer_frustration_index > rep_nt.affective_profile.meyer_frustration_index + 30.0


def test_full_5min_song_alignment_runtime_and_decimation(tmp_path: Path) -> None:
    """
    Benchmarks Stage 2 alignment speed & memory on realistic 5-minute Plastic Love duration
    (264 s original vs 260 s slowed remediation -> triggers automatic 2x CSM decimation).
    """
    sr = 44100
    base = generate_plastic_love_synthetic_benchmark(tmp_path / "base5m", sr=sr, bpm=102.0)
    o = load_audio(base["original"], target_sr=sr, normalize_loudness=False)
    v = load_audio(base["vaporwave"], target_sr=sr, normalize_loudness=False)

    # Tile to ~263s (~4:23) original and ~263s (~4:23) remediation
    o_long = np.tile(o.mono, 7)
    v_long = np.tile(v.mono, 4)

    t0 = time.perf_counter()
    co = extract_cqt_features(o_long, sr=sr)
    cv = extract_cqt_features(v_long, sr=sr)
    pe = estimate_continuous_pitch_shift(co, cv)
    al = align_samples_non_monotonic(co, cv, pe, AlignmentConfig())
    elapsed = time.perf_counter() - t0

    assert abs(pe.pitch_shift_semitones - (-3.86)) <= 0.35
    assert 0.74 <= al.global_tempo_ratio <= 0.85
    assert al.remediation_coverage_ratio >= 0.85
    # Must stay fast on 4.5-min tracks (even on CPU without GPU!)
    assert elapsed < 35.0
