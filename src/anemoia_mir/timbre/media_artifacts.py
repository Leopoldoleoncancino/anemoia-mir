"""Media degradation artifacts: noise floor, stereo width (chorus/Haas), crest factor, wow & flutter."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from anemoia_mir.alignment.path_sdtw import RawAlignedSegment
from anemoia_mir.syntax.vocal_formants import VocalContour


def _noise_floor_db(y_mono: np.ndarray, sr: int) -> float:
    """10th percentile RMS level (dBFS) capturing tape hiss / vinyl noise floor."""
    rms = librosa.feature.rms(y=y_mono, frame_length=2048, hop_length=512)[0]
    active = rms[rms > 1e-7]
    if len(active) < 10:
        return -70.0
    p10 = float(np.percentile(active, 10))
    return float(20.0 * np.log10(p10 + 1e-12))


def _stereo_width(stereo: np.ndarray) -> float:
    """Side-to-Total energy ratio in [0, 1] (0 = mono, 0.5 = balanced stereo, >0.65 = wide/phased)."""
    mid = 0.5 * (stereo[0] + stereo[1])
    side = 0.5 * (stereo[0] - stereo[1])
    e_m = float(np.mean(mid**2)) + 1e-12
    e_s = float(np.mean(side**2)) + 1e-12
    return float(e_s / (e_m + e_s))


def _crest_factor_db(y_mono: np.ndarray) -> float:
    """99.5th-percentile peak to RMS ratio (dB); drops under heavy compression/limiting/cassette saturation."""
    rms = float(np.sqrt(np.mean(y_mono**2))) + 1e-12
    peak = float(np.percentile(np.abs(y_mono), 99.5)) + 1e-12
    return float(20.0 * np.log10(peak / rms))


def _estimate_wow_flutter_cents(
    contour: VocalContour,
    band_hz: tuple[float, float] = (0.5, 6.0),
) -> float:
    """
    Measures RMS pitch modulation (cents) in the 0.5-6 Hz tape wow & flutter band
    over sustained continuous voiced/tonal segments.
    """
    if len(contour.times) < 30:
        return 0.0
    dt = float(np.median(np.diff(contour.times)))
    if dt <= 0:
        return 0.0
    fs = 1.0 / dt
    lo, hi = band_hz
    if hi >= 0.45 * fs:
        hi = 0.40 * fs
    if lo >= hi:
        return 0.0

    sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")

    # Find continuous voiced runs >= 0.8 seconds
    valid = np.isfinite(contour.f0_hz) & (contour.f0_hz > 50.0)
    min_run = max(12, int(0.8 / dt))
    rms_vals: list[float] = []

    i = 0
    n = len(valid)
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        if j - i >= min_run:
            f0_seg = contour.f0_hz[i:j]
            # Convert to cents relative to segment median
            cents = 1200.0 * np.log2(f0_seg / (float(np.median(f0_seg)) + 1e-8))
            # Remove slow melodic linear trend
            t_local = np.arange(len(cents), dtype=np.float64)
            detrended = cents - np.polyval(np.polyfit(t_local, cents, 1), t_local)
            # Only evaluate pitch-stable sustained zones (std < 90 cents avoids fast vocal runs)
            if float(np.std(detrended)) < 90.0:
                try:
                    mod = sosfiltfilt(sos, detrended)
                    rms_vals.append(float(np.sqrt(np.mean(mod**2))))
                except Exception:
                    pass
        i = j

    return round(float(np.median(rms_vals)), 2) if rms_vals else 0.0


def analyze_media_artifacts(
    stereo_orig: np.ndarray,
    stereo_vw: np.ndarray,
    mono_orig: np.ndarray,
    mono_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
    vw_vocal_contour: VocalContour,
    wow_flutter_band_hz: tuple[float, float] = (0.5, 6.0),
) -> dict[str, float]:
    """Computes noise floor delta, stereo width delta, dynamic crest factor delta, and wow & flutter."""
    # Pair stereo slices if segments exist
    if segments:
        o_st_list, v_st_list = [], []
        for seg in segments:
            o0, o1 = max(0, int(seg.orig_start_sec * sr)), min(stereo_orig.shape[1], int(seg.orig_end_sec * sr))
            v0, v1 = max(0, int(seg.vw_start_sec * sr)), min(stereo_vw.shape[1], int(seg.vw_end_sec * sr))
            if o1 - o0 >= 4096 and v1 - v0 >= 4096:
                o_st_list.append(stereo_orig[:, o0:o1])
                v_st_list.append(stereo_vw[:, v0:v1])
        if o_st_list:
            so = np.concatenate(o_st_list, axis=1)
            sv = np.concatenate(v_st_list, axis=1)
        else:
            so, sv = stereo_orig, stereo_vw
    else:
        so, sv = stereo_orig, stereo_vw

    nf_orig = _noise_floor_db(mono_orig, sr)
    nf_vw = _noise_floor_db(mono_vw, sr)

    sw_orig = _stereo_width(so)
    sw_vw = _stereo_width(sv)

    cf_orig = _crest_factor_db(np.mean(so, axis=0))
    cf_vw = _crest_factor_db(np.mean(sv, axis=0))

    wf_cents = _estimate_wow_flutter_cents(vw_vocal_contour, band_hz=wow_flutter_band_hz)

    return {
        "noise_floor_delta_db": round(nf_vw - nf_orig, 2),
        "stereo_width_orig": round(sw_orig, 3),
        "stereo_width_vw": round(sw_vw, 3),
        "stereo_width_delta": round(sw_vw - sw_orig, 3),
        "crest_factor_orig_db": round(cf_orig, 2),
        "crest_factor_vw_db": round(cf_vw, 2),
        "crest_factor_delta_db": round(cf_vw - cf_orig, 2),
        "wow_flutter_cents_rms": wf_cents,
    }
