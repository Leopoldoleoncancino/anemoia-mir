"""Paired spectral brightness, low-pass roll-off, and spectral tilt comparison."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from anemoia_mir.alignment.path_sdtw import RawAlignedSegment


@dataclass(slots=True)
class SpectralLossResult:
    freqs_hz: np.ndarray
    orig_mean_db: np.ndarray
    vw_mean_db: np.ndarray
    spectral_centroid_orig_hz: float
    spectral_centroid_vw_hz: float
    spectral_centroid_delta_pct: float
    rolloff_85_orig_hz: float
    rolloff_85_vw_hz: float
    rolloff_85_delta_hz: float
    rolloff_95_orig_hz: float
    rolloff_95_vw_hz: float
    rolloff_95_delta_hz: float
    high_freq_energy_loss_db_gt4k: float
    spectral_tilt_orig_db_oct: float
    spectral_tilt_vw_db_oct: float
    spectral_tilt_delta_db_oct: float


def _concat_aligned_slices(
    y_orig: np.ndarray,
    y_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts concatenated aligned audio slices so spectral comparison is strictly paired."""
    if not segments:
        return y_orig, y_vw
    orig_chunks, vw_chunks = [], []
    for seg in segments:
        o0, o1 = max(0, int(seg.orig_start_sec * sr)), min(len(y_orig), int(seg.orig_end_sec * sr))
        v0, v1 = max(0, int(seg.vw_start_sec * sr)), min(len(y_vw), int(seg.vw_end_sec * sr))
        if o1 - o0 >= 4096 and v1 - v0 >= 4096:
            orig_chunks.append(y_orig[o0:o1])
            vw_chunks.append(y_vw[v0:v1])
    if not orig_chunks:
        return y_orig, y_vw
    return np.concatenate(orig_chunks), np.concatenate(vw_chunks)


def _compute_spectral_tilt(freqs: np.ndarray, power_db: np.ndarray) -> float:
    """Linear slope of log-power spectrum vs log2(frequency) in dB/octave over 200 Hz–12 kHz."""
    mask = (freqs >= 200.0) & (freqs <= 12000.0) & np.isfinite(power_db)
    if int(np.sum(mask)) < 10:
        return 0.0
    x = np.log2(freqs[mask])
    y = power_db[mask]
    return float(np.polyfit(x, y, 1)[0])


def _power_centroid_and_rolloff(
    freqs: np.ndarray,
    power_spec: np.ndarray,
    max_freq_hz: float = 16000.0,
) -> tuple[float, float, float]:
    """
    Computes power-weighted spectral centroid and 85%/95% roll-off frequencies over [40 Hz, 16 kHz].
    Using power (S^2) instead of linear magnitude (|S|) prevents faint high-frequency cassette hiss
    from biasing low-pass brightness measurements upward.
    """
    mask = (freqs >= 40.0) & (freqs <= max_freq_hz)
    f = freqs[mask].astype(np.float64)
    p = power_spec[mask].astype(np.float64)
    p_sum = float(np.sum(p)) + 1e-15
    p_norm = p / p_sum

    centroid = float(np.sum(f * p_norm))
    cdf = np.cumsum(p_norm)
    idx85 = int(np.searchsorted(cdf, 0.85))
    idx95 = int(np.searchsorted(cdf, 0.95))
    ro85 = float(f[min(idx85, len(f) - 1)])
    ro95 = float(f[min(idx95, len(f) - 1)])
    return centroid, ro85, ro95


def analyze_spectral_degradation(
    y_orig: np.ndarray,
    y_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
    n_fft: int = 4096,
    hop_length: int = 512,
    high_freq_cutoff_hz: float = 4000.0,
) -> SpectralLossResult:
    """Computes paired low-pass brightness loss, roll-off, high-frequency energy drop, and tilt."""
    o_slice, v_slice = _concat_aligned_slices(y_orig, y_vw, sr, segments)

    s_orig = np.abs(librosa.stft(o_slice, n_fft=n_fft, hop_length=hop_length)).astype(np.float32)
    s_vw = np.abs(librosa.stft(v_slice, n_fft=n_fft, hop_length=hop_length)).astype(np.float32)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft).astype(np.float32)

    p_orig = np.mean(s_orig**2, axis=1) + 1e-12
    p_vw = np.mean(s_vw**2, axis=1) + 1e-12
    # Normalize total power to 0 dB reference so relative spectral shape (low-pass) is isolated
    p_orig_norm = p_orig / (np.sum(p_orig) + 1e-12)
    p_vw_norm = p_vw / (np.sum(p_vw) + 1e-12)
    orig_db = (10.0 * np.log10(p_orig_norm + 1e-12)).astype(np.float32)
    vw_db = (10.0 * np.log10(p_vw_norm + 1e-12)).astype(np.float32)

    cent_orig, ro85_orig, ro95_orig = _power_centroid_and_rolloff(freqs, p_orig)
    cent_vw, ro85_vw, ro95_vw = _power_centroid_and_rolloff(freqs, p_vw)
    cent_delta_pct = ((cent_vw - cent_orig) / max(cent_orig, 1.0)) * 100.0

    hf_mask = (freqs >= high_freq_cutoff_hz) & (freqs <= 16000.0)
    hf_ratio_orig = float(np.sum(p_orig_norm[hf_mask])) + 1e-12
    hf_ratio_vw = float(np.sum(p_vw_norm[hf_mask])) + 1e-12
    hf_loss_db = float(10.0 * np.log10(hf_ratio_vw / hf_ratio_orig))

    tilt_orig = _compute_spectral_tilt(freqs, orig_db)
    tilt_vw = _compute_spectral_tilt(freqs, vw_db)

    return SpectralLossResult(
        freqs_hz=freqs,
        orig_mean_db=orig_db,
        vw_mean_db=vw_db,
        spectral_centroid_orig_hz=round(cent_orig, 1),
        spectral_centroid_vw_hz=round(cent_vw, 1),
        spectral_centroid_delta_pct=round(float(cent_delta_pct), 2),
        rolloff_85_orig_hz=round(ro85_orig, 1),
        rolloff_85_vw_hz=round(ro85_vw, 1),
        rolloff_85_delta_hz=round(float(ro85_vw - ro85_orig), 1),
        rolloff_95_orig_hz=round(ro95_orig, 1),
        rolloff_95_vw_hz=round(ro95_vw, 1),
        rolloff_95_delta_hz=round(float(ro95_vw - ro95_orig), 1),
        high_freq_energy_loss_db_gt4k=round(hf_loss_db, 2),
        spectral_tilt_orig_db_oct=round(tilt_orig, 2),
        spectral_tilt_vw_db_oct=round(tilt_vw, 2),
        spectral_tilt_delta_db_oct=round(float(tilt_vw - tilt_orig), 2),
    )
