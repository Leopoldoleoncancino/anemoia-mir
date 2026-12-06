"""High-resolution Constant-Q Transform (36 bins/octave) and CENS chroma extraction."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass(slots=True)
class CQTFeatures:
    """High-resolution pitch features for microtonal varispeed alignment."""

    cqt_log: np.ndarray  # (n_bins, n_frames) log-compressed CQT magnitude
    chroma_36: np.ndarray  # (36, n_frames) L2-normalized 33.3-cent folded chroma
    chroma_12: np.ndarray  # (12, n_frames) L2-normalized 12-semitone chroma
    frame_times: np.ndarray  # (n_frames,) seconds
    sr: int
    hop_length: int
    bins_per_octave: int


def extract_cqt_features(
    y_mono: np.ndarray,
    sr: int = 44100,
    hop_length: int = 2048,
    bins_per_octave: int = 36,
    n_octaves: int = 6,
    fmin_note: str = "C1",
) -> CQTFeatures:
    """Extracts 36-bpo log-CQT and smoothed CENS-style 36-bin & 12-bin chromagrams."""
    n_bins = bins_per_octave * n_octaves
    fmin = float(librosa.note_to_hz(fmin_note))

    cqt_mag = np.abs(
        librosa.cqt(
            y=y_mono,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
        )
    ).astype(np.float32)

    # Log compression (gamma=10 enhances quiet harmonic partials under low-pass filtering)
    cqt_log = np.log1p(10.0 * cqt_mag).astype(np.float32)

    # Fold 6 octaves into 36 pitch-class bins (33.3 cents resolution)
    n_frames = cqt_log.shape[1]
    reshaped = cqt_log.reshape(n_octaves, bins_per_octave, n_frames)
    # Weight mid-octaves (C2-C6) slightly higher to reduce sub-bass/noise dominance
    octave_weights = np.array([0.6, 1.0, 1.2, 1.2, 1.0, 0.7], dtype=np.float32)[:n_octaves]
    chroma_36 = np.tensordot(octave_weights, reshaped, axes=([0], [0])).astype(np.float32)

    # Short temporal smoothing (~140 ms) to suppress percussive transients
    chroma_36 = uniform_filter1d(chroma_36, size=3, axis=1, mode="nearest")
    # L2 normalize per frame
    norms_36 = np.linalg.norm(chroma_36, axis=0, keepdims=True) + 1e-8
    chroma_36 = (chroma_36 / norms_36).astype(np.float32)

    # Fold 36-bin chroma to standard 12-bin chroma centered symmetrically on [-33c, 0c, +33c]
    step = bins_per_octave // 12
    centered_36 = np.roll(chroma_36, shift=step // 2, axis=0)
    chroma_12 = centered_36.reshape(12, step, n_frames).sum(axis=1)
    norms_12 = np.linalg.norm(chroma_12, axis=0, keepdims=True) + 1e-8
    chroma_12 = (chroma_12 / norms_12).astype(np.float32)

    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length).astype(
        np.float32
    )

    return CQTFeatures(
        cqt_log=cqt_log,
        chroma_36=chroma_36,
        chroma_12=chroma_12,
        frame_times=frame_times,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
    )


def shift_cqt_linear(cqt_log: np.ndarray, shift_bins: int) -> np.ndarray:
    """Shifts a full log-frequency CQT along the pitch axis (zero-padded at boundaries)."""
    out = np.zeros_like(cqt_log)
    if shift_bins == 0:
        return cqt_log.copy()
    if shift_bins > 0:
        out[shift_bins:, :] = cqt_log[:-shift_bins, :]
    else:
        out[:shift_bins, :] = cqt_log[-shift_bins:, :]
    return out


def stack_context(feat: np.ndarray, context_frames: int = 3) -> np.ndarray:
    """Stacks temporal neighbors [-k..+k] and L2-normalizes for robust diagonal CSM matching."""
    if context_frames <= 0:
        norms = np.linalg.norm(feat, axis=0, keepdims=True) + 1e-8
        return (feat / norms).astype(np.float32)

    n_dim, n_frames = feat.shape
    padded = np.pad(feat, ((0, 0), (context_frames, context_frames)), mode="edge")
    slices = [
        padded[:, offset : offset + n_frames] for offset in range(2 * context_frames + 1)
    ]
    stacked = np.vstack(slices).astype(np.float32)
    norms = np.linalg.norm(stacked, axis=0, keepdims=True) + 1e-8
    return (stacked / norms).astype(np.float32)
