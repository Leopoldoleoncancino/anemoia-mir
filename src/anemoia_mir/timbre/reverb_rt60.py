"""Blind paired reverberation estimation (ΔRT60 & ΔDRR) for mallsoft / spatial remediation analysis."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from anemoia_mir.alignment.path_sdtw import RawAlignedSegment
from anemoia_mir.timbre.spectral_loss import _concat_aligned_slices


def _estimate_rt60_and_drr_single(y: np.ndarray, sr: int) -> tuple[float, float]:
    """
    Estimates effective reverberation time (RT60, sec) and Direct-to-Reverberant Ratio (DRR, dB)
    from percussive/transient decay tails in the 500 Hz–6 kHz band (where room reverb dominates).

    By comparing ΔRT60 = RT60_vw - RT60_orig over identical aligned segments, native 1980s City Pop
    studio reverb cancels out, isolating reverberation added during Vaporwave remediation.
    """
    if len(y) < sr:
        return 0.5, 6.0

    # Bandpass 500 Hz - 6000 Hz to avoid sub-bass ringing and ultrasonic hiss
    nyq = 0.5 * sr
    hi = min(6000.0, nyq * 0.9)
    sos = butter(4, [500.0, hi], btype="bandpass", fs=sr, output="sos")
    y_bp = sosfiltfilt(sos, y).astype(np.float32)

    hop = 256  # ~5.8 ms at 44.1 kHz
    frame_len = 1024
    rms = librosa.feature.rms(y=y_bp, frame_length=frame_len, hop_length=hop)[0]
    env_db = 20.0 * np.log10(rms + 1e-8)
    dt = hop / sr

    # Find strong transient peaks (snare/vocal attacks) separated by >= 180 ms
    min_dist = max(1, int(0.18 / dt))
    prominence = max(3.0, float(np.std(env_db) * 0.6))
    peaks, _ = find_peaks(env_db, distance=min_dist, prominence=prominence)

    if len(peaks) < 3:
        # Fallback using modulation index (reverberation smears temporal envelope modulation)
        mod_depth = float(np.percentile(env_db, 90) - np.percentile(env_db, 10))
        rt60_fb = float(np.clip(2.8 - 0.08 * mod_depth, 0.35, 4.5))
        drr_fb = float(np.clip((mod_depth - 14.0) * 0.5, -8.0, 12.0))
        return rt60_fb, drr_fb

    rt60_samples: list[float] = []
    drr_samples: list[float] = []

    early_frames = max(2, int(0.050 / dt))  # 0..50 ms direct/early energy (C50-like)
    late_end_frames = max(early_frames + 4, int(0.450 / dt))  # 50..450 ms reverberant tail

    for pk in peaks:
        if pk + late_end_frames >= len(env_db):
            continue

        # 1. Early-to-Late Energy Ratio (proxy for DRR / C50)
        e_early = float(np.sum(rms[pk : pk + early_frames] ** 2)) + 1e-12
        e_late = float(np.sum(rms[pk + early_frames : pk + late_end_frames] ** 2)) + 1e-12
        drr_db = float(10.0 * np.log10(e_early / e_late))
        if -15.0 <= drr_db <= 25.0:
            drr_samples.append(drr_db)

        # 2. Monotonic decay slope fit until next transient rise or 350 ms window
        tail = env_db[pk : pk + late_end_frames]
        # Stop at first significant upward jump (new note/drum hit)
        diffs = np.diff(tail)
        stop_idx = len(tail)
        for k in range(3, len(diffs)):
            if diffs[k] > 2.2:
                stop_idx = k + 1
                break
        if stop_idx < 8:
            continue

        seg_db = tail[:stop_idx]
        t_axis = np.arange(stop_idx, dtype=np.float64) * dt
        slope_db_per_sec = float(np.polyfit(t_axis, seg_db, 1)[0])
        if slope_db_per_sec < -6.0:  # Must actually decay
            rt60_est = -60.0 / slope_db_per_sec
            if 0.15 <= rt60_est <= 6.0:
                rt60_samples.append(float(rt60_est))

    # Median is robust against dense musical passages; 65th percentile favors cleaner decays
    if rt60_samples:
        rt60 = float(np.percentile(rt60_samples, 55))
    else:
        rt60 = 0.85

    if drr_samples:
        drr = float(np.median(drr_samples))
    else:
        drr = 4.0

    return round(rt60, 3), round(drr, 2)


def analyze_reverb_delta(
    y_orig: np.ndarray,
    y_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
) -> tuple[float, float, float, float, float, float]:
    """
    Returns (rt60_orig, rt60_vw, rt60_delta, drr_orig, drr_vw, drr_delta)
    computed on strictly aligned segments.
    """
    o_slice, v_slice = _concat_aligned_slices(y_orig, y_vw, sr, segments)
    rt60_o, drr_o = _estimate_rt60_and_drr_single(o_slice, sr)
    rt60_v, drr_v = _estimate_rt60_and_drr_single(v_slice, sr)
    return (
        rt60_o,
        rt60_v,
        round(rt60_v - rt60_o, 3),
        drr_o,
        drr_v,
        round(drr_v - drr_o, 2),
    )
