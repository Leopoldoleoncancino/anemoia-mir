"""Continuous microtonal pitch-shift (semitones/cents) and varispeed coupling estimator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from anemoia_mir.alignment.cqt_features import CQTFeatures, shift_cqt_linear, stack_context


@dataclass(slots=True)
class PitchShiftEstimate:
    pitch_shift_semitones: float
    pitch_shift_cents: float
    tuning_deviation_cents: float
    best_bin_shift: int
    confidence: float


def _subsample_frames(mat: np.ndarray, max_frames: int = 420) -> np.ndarray:
    n_frames = mat.shape[1]
    if n_frames <= max_frames:
        return mat
    idx = np.linspace(0, n_frames - 1, max_frames, dtype=int)
    return mat[:, idx]


def _normalize_cols(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=0, keepdims=True) + 1e-8
    return (mat / norms).astype(np.float32)


def whiten_cqt_salience(cqt_log: np.ndarray, bpo: int = 36) -> np.ndarray:
    """
    Subtracts the local 1-octave spectral envelope along the frequency axis and zero-means each frame.
    Produces pitch-salience peaks completely invariant to Vaporwave low-pass filters, EQ, and reverb tilt.
    """
    env = uniform_filter1d(cqt_log, size=bpo, axis=0, mode="nearest")
    salience = np.maximum(0.0, cqt_log - env)
    salience = salience - np.mean(salience, axis=0, keepdims=True)
    return _normalize_cols(salience)


def _diagonal_coherence_score(orig_ctx: np.ndarray, vw_ctx: np.ndarray) -> float:
    """
    Tempo-, loop-, and partial-sampling-invariant pitch match score.
    Rewards coherent multi-frame harmonic sequences across both 1:1 and slowed (~0.75x) diagonals.
    """
    sim = orig_ctx.T @ vw_ctx  # (N_orig, N_vw)
    n_o, n_v = sim.shape
    if n_o >= 5 and n_v >= 5:
        diag1 = (sim[:-2, :-2] + sim[1:-1, 1:-1] + sim[2:, 2:]) / 3.0
        diag_slow = (sim[:-2, :-3] + sim[1:-1, 1:-2] + sim[2:, 3:]) / 3.0
        best_a = np.max(diag1, axis=0)
        best_b = np.max(diag_slow, axis=0)
        m = min(len(best_a), len(best_b))
        best_per_vw = np.maximum(best_a[:m], best_b[:m])
    else:
        best_per_vw = np.max(sim, axis=0)

    k = max(1, int(0.40 * len(best_per_vw)))
    topk = np.partition(best_per_vw, -k)[-k:]
    return float(np.mean(topk))


def estimate_continuous_pitch_shift(
    orig: CQTFeatures,
    vw: CQTFeatures,
    max_semitones: int = 12,
) -> PitchShiftEstimate:
    """
    Estimates continuous pitch shift (in semitones & cents) invariant to tempo stretching,
    partial sampling, low-pass filtering, reverb tilt, and looping.

    Uses spectrally whitened 36-bpo log-CQT (register-accurate & low-pass invariant)
    combined with zero-mean 36-bin chroma across ALL shifts in [-max_semitones, +max_semitones],
    plus parabolic sub-bin interpolation (~3-8 cent precision).
    """
    bpo = orig.bins_per_octave
    cents_per_bin = 1200.0 / bpo
    max_bins = int(round(max_semitones * (bpo / 12.0)))

    # 1. Zero-mean 36-bin chroma (high SNR pitch-class correlation)
    orig_c36 = _subsample_frames(orig.chroma_36, 380)
    vw_c36 = _subsample_frames(vw.chroma_36, 380)
    orig_c36 = orig_c36 - np.mean(orig_c36, axis=0, keepdims=True)
    vw_c36 = vw_c36 - np.mean(vw_c36, axis=0, keepdims=True)
    orig_c36_b = _normalize_cols(uniform_filter1d(orig_c36, size=3, axis=0, mode="wrap"))
    vw_c36_b = _normalize_cols(uniform_filter1d(vw_c36, size=3, axis=0, mode="wrap"))
    vw_c36_ctx = stack_context(vw_c36_b, context_frames=3)

    chroma_scores = np.empty(bpo, dtype=np.float64)
    for mod_s in range(bpo):
        shifted = np.roll(orig_c36_b, shift=mod_s, axis=0)
        orig_ctx = stack_context(shifted, context_frames=3)
        chroma_scores[mod_s] = _diagonal_coherence_score(orig_ctx, vw_c36_ctx)

    # 2. Spectrally whitened 36-bpo log-CQT in core harmonic band (C2..C6)
    lo_bin = min(bpo, orig.cqt_log.shape[0] // 4)
    hi_bin = min(orig.cqt_log.shape[0], lo_bin + 4 * bpo)
    orig_w = whiten_cqt_salience(_subsample_frames(orig.cqt_log, 360), bpo=bpo)
    vw_w = whiten_cqt_salience(_subsample_frames(vw.cqt_log, 360), bpo=bpo)
    vw_cqt_ctx = stack_context(_normalize_cols(vw_w[lo_bin:hi_bin, :]), context_frames=2)

    shifts = np.arange(-max_bins, max_bins + 1, dtype=int)
    combined_scores = np.empty(len(shifts), dtype=np.float64)

    for idx, lin_s in enumerate(shifts):
        sh = shift_cqt_linear(orig_w, int(lin_s))[lo_bin:hi_bin, :]
        cqt_sim = _diagonal_coherence_score(stack_context(_normalize_cols(sh), context_frames=2), vw_cqt_ctx)
        ch_sim = float(chroma_scores[int(lin_s) % bpo])
        octave_prior = 0.015 * (abs(int(lin_s)) / bpo)
        combined_scores[idx] = 0.65 * cqt_sim + 0.35 * ch_sim - octave_prior

    best_idx = int(np.argmax(combined_scores))
    best_s = int(shifts[best_idx])
    best_score = float(combined_scores[best_idx])

    # 3. Parabolic sub-bin interpolation around best_idx
    if 0 < best_idx < len(shifts) - 1:
        y_m1 = float(combined_scores[best_idx - 1])
        y_0 = float(combined_scores[best_idx])
        y_p1 = float(combined_scores[best_idx + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        if abs(denom) > 1e-9 and y_0 >= y_m1 and y_0 >= y_p1:
            sub_offset = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
        else:
            sub_offset = 0.0
    else:
        sub_offset = 0.0

    continuous_bins = best_s + sub_offset
    cents = continuous_bins * cents_per_bin
    semitones = cents / 100.0
    nearest_st = round(semitones)
    tuning_dev = cents - nearest_st * 100.0

    return PitchShiftEstimate(
        pitch_shift_semitones=round(float(semitones), 2),
        pitch_shift_cents=round(float(cents), 1),
        tuning_deviation_cents=round(float(tuning_dev), 1),
        best_bin_shift=best_s,
        confidence=round(float(np.clip(best_score, 0.0, 1.0)), 3),
    )


def evaluate_varispeed_coupling(
    tempo_ratio: float, pitch_shift_cents: float, tolerance_cents: float = 40.0
) -> tuple[bool, float]:
    """
    Tests whether pitch shift and tempo slowdown are physically coupled (vinyl/tape varispeed):
        expected_cents = 1200 * log2(tempo_ratio)
    """
    if tempo_ratio <= 0.05:
        return False, 999.0
    expected_cents = 1200.0 * float(np.log2(tempo_ratio))
    err = abs(pitch_shift_cents - expected_cents)
    return (err <= tolerance_cents), round(float(err), 1)
