"""Synthetic City Pop -> Vaporwave / Future Funk audio generator for deterministic validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, fftconvolve, sosfilt

# Midi notes for a 16-bar City Pop progression in F# minor / A major (Plastic Love-inspired)
# Bars 1-4:  F#m7 | Bm7 | E7 | Amaj7 (intro / verse A)
# Bars 5-8:  Dmaj7 | C#7 | F#m7 | F#m7 (cadential resolution!)
# Bars 9-12: Bm7 | E7 | C#m7 | C#7  (pre-cadential tension build -> resolves to F#m7 at bar 13!)
# Bars 13-16: F#m7 | Dmaj7 | C#7 | F#m7 (full resolution & outro)
_CITY_POP_CHORDS_MIDI: list[tuple[int, list[int], int]] = [
    (42, [54, 57, 61, 64], 69),  # Bar 1: F#m7
    (47, [59, 62, 66, 69], 71),  # Bar 2: Bm7
    (40, [52, 56, 59, 62], 68),  # Bar 3: E7
    (45, [57, 61, 64, 68], 73),  # Bar 4: Amaj7
    (50, [62, 66, 69, 73], 73),  # Bar 5: Dmaj7
    (49, [61, 65, 68, 71], 71),  # Bar 6: C#7
    (42, [54, 57, 61, 64], 69),  # Bar 7: F#m7
    (42, [54, 57, 61, 64], 66),  # Bar 8: F#m7
    (47, [59, 62, 66, 69], 71),  # Bar 9: Bm7   <-- Pre-cadential loop start
    (40, [52, 56, 59, 62], 71),  # Bar 10: E7
    (49, [61, 64, 68, 71], 73),  # Bar 11: C#m7
    (49, [61, 65, 68, 71], 71),  # Bar 12: C#7  <-- Tension peak (cut before Bar 13 F#m7!)
    (42, [54, 57, 61, 64], 69),  # Bar 13: F#m7 (Resolution denied by Vaporwave loop!)
    (50, [62, 66, 69, 73], 73),  # Bar 14: Dmaj7
    (49, [61, 65, 68, 71], 71),  # Bar 15: C#7
    (42, [54, 57, 61, 64], 69),  # Bar 16: F#m7
]


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _synth_rhodes_chord(midi_notes: list[int], dur: float, sr: int) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, t / 0.015) * np.exp(-t / 1.4)
    y = np.zeros(n, dtype=np.float32)
    for m in midi_notes:
        f = _midi_to_hz(m)
        y += (
            0.55 * np.sin(2 * np.pi * f * t)
            + 0.28 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 2.0)
            + 0.14 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t * 4.0)
            + 0.06 * np.sin(2 * np.pi * 5 * f * t) * np.exp(-t * 7.0)
        )
    return (y * env * 0.22).astype(np.float32)


def _synth_vocal_phrase(midi_note: int, dur: float, sr: int) -> np.ndarray:
    """Synthesizes a formant-rich singing vocal tone (F1~620 Hz, F2~1650 Hz) with subtle vibrato."""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    f0 = _midi_to_hz(midi_note)
    # Gentle vibrato & breath envelope
    vib = f0 * (1.0 + 0.008 * np.sin(2 * np.pi * 5.2 * t))
    phase = 2.0 * np.pi * np.cumsum(vib) / sr
    # Rich glottal-like pulse wave (harmonics 1..12)
    glottal = np.zeros(n, dtype=np.float32)
    for h in range(1, 13):
        glottal += (1.0 / (h**0.85)) * np.sin(h * phase)

    # Apply two vocal tract formant resonances (F1=620 Hz, F2=1650 Hz)
    sos_f1 = butter(2, [480.0, 780.0], btype="bandpass", fs=sr, output="sos")
    sos_f2 = butter(2, [1400.0, 1950.0], btype="bandpass", fs=sr, output="sos")
    vox = 0.65 * sosfilt(sos_f1, glottal) + 0.45 * sosfilt(sos_f2, glottal) + 0.18 * glottal

    env = np.minimum(1.0, t / 0.06) * np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.08))
    return (vox * env * 0.26).astype(np.float32)


def _synth_drums_bar(bar_dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesizes crisp 1980s City Pop 4-on-the-floor kick + snare on 2&4 + bright 8th hi-hats."""
    n = int(bar_dur * sr)
    y = np.zeros(n, dtype=np.float32)
    beat_s = bar_dur / 4.0

    # Kick on beats 0, 1, 2, 3
    for b in range(4):
        idx = int(b * beat_s * sr)
        k_len = min(int(0.16 * sr), n - idx)
        if k_len <= 0:
            continue
        tk = np.arange(k_len, dtype=np.float32) / sr
        freq = 135.0 * np.exp(-tk * 26.0) + 48.0
        kick = np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-tk * 18.0) * 0.55
        y[idx : idx + k_len] += kick

    # Snare on beats 1, 3 (bright noise + 200 Hz body)
    sos_sn = butter(2, [1200.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    for b in (1, 3):
        idx = int(b * beat_s * sr)
        s_len = min(int(0.18 * sr), n - idx)
        if s_len <= 0:
            continue
        ts = np.arange(s_len, dtype=np.float32) / sr
        noise = sosfilt(sos_sn, rng.standard_normal(s_len).astype(np.float32))
        body = np.sin(2 * np.pi * 205.0 * ts) * np.exp(-ts * 22.0)
        snare = (0.45 * noise * np.exp(-ts * 19.0) + 0.25 * body) * 0.65
        y[idx : idx + s_len] += snare

    # Bright 8th-note hi-hats (> 6 kHz)
    sos_hh = butter(2, 6500.0, btype="highpass", fs=sr, output="sos")
    for e in range(8):
        idx = int(e * (beat_s / 2.0) * sr)
        h_len = min(int(0.055 * sr), n - idx)
        if h_len <= 0:
            continue
        th = np.arange(h_len, dtype=np.float32) / sr
        hh = sosfilt(sos_hh, rng.standard_normal(h_len).astype(np.float32)) * np.exp(-th * 55.0) * 0.30
        y[idx : idx + h_len] += hh

    return y


def _apply_varispeed(stereo: np.ndarray, speed_ratio: float, sr: int) -> np.ndarray:
    """Simulates true vinyl/tape varispeed: tempo scales by speed_ratio AND pitch by 12*log2(speed_ratio)."""
    effective_in_sr = int(round(sr * speed_ratio))
    l_ch = soxr.resample(stereo[0], effective_in_sr, sr, quality="HQ")
    r_ch = soxr.resample(stereo[1], effective_in_sr, sr, quality="HQ")
    return np.vstack([l_ch, r_ch]).astype(np.float32)


def _apply_hall_reverb(stereo: np.ndarray, sr: int, rt60_sec: float = 2.0, wet: float = 0.45, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ir_len = int(min(rt60_sec * 1.1, 3.0) * sr)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay = np.exp(-6.9078 * t / max(rt60_sec, 0.2))  # -60 dB at t = rt60_sec
    sos_damp = butter(2, 3200.0, btype="lowpass", fs=sr, output="sos")

    out = np.empty_like(stereo)
    for ch in range(2):
        ir = sosfilt(sos_damp, rng.standard_normal(ir_len).astype(np.float32)) * decay
        ir /= np.sqrt(np.sum(ir**2)) + 1e-8
        conv = fftconvolve(stereo[ch], ir, mode="full")[: stereo.shape[1]]
        out[ch] = (1.0 - wet) * stereo[ch] + wet * conv
    return out.astype(np.float32)


def _apply_wow_flutter(stereo: np.ndarray, sr: int, depth_ms: float = 1.6, rate_hz: float = 2.2) -> np.ndarray:
    """Applies subtle VHS/cassette tape pitch modulation (wow & flutter)."""
    n = stereo.shape[1]
    t = np.arange(n, dtype=np.float64) / sr
    delay_samples = (depth_ms * 1e-3 * sr) * (0.5 + 0.5 * np.sin(2 * np.pi * rate_hz * t))
    read_idx = np.clip(np.arange(n, dtype=np.float64) - delay_samples, 0.0, n - 1.001)
    idx0 = read_idx.astype(np.int64)
    frac = (read_idx - idx0).astype(np.float32)
    out = np.empty_like(stereo)
    for ch in range(2):
        out[ch] = (1.0 - frac) * stereo[ch, idx0] + frac * stereo[ch, idx0 + 1]
    return out


def generate_plastic_love_synthetic_benchmark(
    out_dir: Path | str,
    sr: int = 44100,
    bpm: float = 102.0,
) -> dict[str, Path]:
    """
    Generates a deterministic 3-track synthetic benchmark modeled on Plastic Love (102 BPM, F#m):
      1. original_citypop_102bpm.wav
      2. remediation_vaporwave_080x.wav  (-20% varispeed, -3.86 st, pre-cadential loop x4, low-pass, reverb, wow/flutter)
      3. remediation_futurefunk_116x.wav (+16% speedup, +2.57 st, bright, punchy chorus loop)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    bar_dur = (60.0 / bpm) * 4.0
    n_bars = len(_CITY_POP_CHORDS_MIDI)
    total_samples = int(n_bars * bar_dur * sr)

    left = np.zeros(total_samples, dtype=np.float32)
    right = np.zeros(total_samples, dtype=np.float32)

    for bar_idx, (bass_m, chord_ms, vox_m) in enumerate(_CITY_POP_CHORDS_MIDI):
        s0 = int(bar_idx * bar_dur * sr)
        bar_n = min(int(bar_dur * sr), total_samples - s0)
        dur = bar_n / sr
        t = np.arange(bar_n, dtype=np.float32) / sr

        # Rhodes chord (stereo-widened slightly)
        rhodes = _synth_rhodes_chord(chord_ms, dur, sr)[:bar_n]
        # Funk bass (8th-note syncopation)
        f_bass = _midi_to_hz(bass_m)
        bass_env = 0.65 + 0.35 * np.maximum(0.0, np.sin(2 * np.pi * (bpm / 30.0) * t))
        bass = (0.35 * np.sin(2 * np.pi * f_bass * t) + 0.12 * np.sin(4 * np.pi * f_bass * t)) * bass_env
        # Center-panned singing vocal phrase
        vox = _synth_vocal_phrase(vox_m, dur, sr)[:bar_n]
        # Crisp 80s drums
        drums = _synth_drums_bar(dur, sr, rng)[:bar_n]

        left[s0 : s0 + bar_n] += 0.95 * rhodes + bass + vox + drums
        right[s0 : s0 + bar_n] += 0.80 * np.roll(rhodes, 60) + bass + vox + drums

    orig_stereo = np.vstack([left, right])
    orig_stereo /= float(np.max(np.abs(orig_stereo))) + 1e-8
    orig_stereo *= 0.85

    # --- REMEDIATION 1: Classic Vaporwave / Mallsoft ---
    # Sample bars 9..12 (pre-cadential Bm7-E7-C#m7-C#7, cutting right before Bar 13 F#m7 resolution!)
    loop_start = int(8 * bar_dur * sr)
    loop_end = int(12 * bar_dur * sr)
    pre_cad_slice = orig_stereo[:, loop_start:loop_end]
    # Short micro-glitch stutter from bar 9 (0.45 s before varispeed -> ~0.56 s after)
    glitch_slice = orig_stereo[:, loop_start : loop_start + int(0.45 * sr)]

    # Assemble: Intro (bars 1-2) + 4× pre-cadential loop + 2× micro-glitch + 1× pre-cadential loop
    intro_slice = orig_stereo[:, 0 : int(2 * bar_dur * sr)]
    vw_raw = np.concatenate(
        [intro_slice, pre_cad_slice, pre_cad_slice, pre_cad_slice, pre_cad_slice, glitch_slice, glitch_slice, pre_cad_slice],
        axis=1,
    )
    # Apply true 0.80x varispeed (-20% tempo, -3.863 semitones)
    vw_slow = _apply_varispeed(vw_raw, speed_ratio=0.80, sr=sr)
    # Apply warm analog low-pass filter (2600 Hz)
    sos_lp = butter(4, 2600.0, btype="lowpass", fs=sr, output="sos")
    vw_lp = np.vstack([sosfilt(sos_lp, vw_slow[0]), sosfilt(sos_lp, vw_slow[1])]).astype(np.float32)
    # Apply mallsoft hall reverb (RT60 = 2.2 s)
    vw_rev = _apply_hall_reverb(vw_lp, sr=sr, rt60_sec=2.2, wet=0.52, seed=11)
    # Add VHS wow & flutter + slight Haas stereo widening + cassette hiss
    vw_wf = _apply_wow_flutter(vw_rev, sr=sr, depth_ms=1.8, rate_hz=2.1)
    vw_wf[1] = np.roll(vw_wf[1], int(0.012 * sr))  # 12 ms Haas stereo widen
    vw_wf += (rng.standard_normal(vw_wf.shape).astype(np.float32) * 0.004)
    vw_wf /= float(np.max(np.abs(vw_wf))) + 1e-8
    vw_wf *= 0.85

    # --- REMEDIATION 2: Future Funk Control ---
    # Sample upbeat resolved chorus (bars 5..8: Dmaj7-C#7-F#m7-F#m7) repeated twice + bars 13..16
    ff_slice1 = orig_stereo[:, int(4 * bar_dur * sr) : int(8 * bar_dur * sr)]
    ff_slice2 = orig_stereo[:, int(12 * bar_dur * sr) : int(16 * bar_dur * sr)]
    ff_raw = np.concatenate([ff_slice1, ff_slice1, ff_slice2, ff_slice1], axis=1)
    ff_fast = _apply_varispeed(ff_raw, speed_ratio=1.16, sr=sr)
    ff_fast /= float(np.max(np.abs(ff_fast))) + 1e-8
    ff_fast *= 0.88

    p_orig = out / "original_citypop_102bpm.wav"
    p_vw = out / "remediation_vaporwave_080x.wav"
    p_ff = out / "remediation_futurefunk_116x.wav"

    sf.write(str(p_orig), orig_stereo.T, sr, subtype="PCM_24")
    sf.write(str(p_vw), vw_wf.T, sr, subtype="PCM_24")
    sf.write(str(p_ff), ff_fast.T, sr, subtype="PCM_24")

    return {"original": p_orig, "vaporwave": p_vw, "future_funk": p_ff}
