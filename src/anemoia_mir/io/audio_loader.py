"""Audio loading, high-quality soxr resampling, and LUFS loudness normalization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import soxr


@dataclass(slots=True)
class AudioTrack:
    """Canonical stereo + mono float32 audio representation at target sample rate."""

    path: Path
    sr: int
    stereo: np.ndarray  # shape: (2, n_samples), float32
    mono: np.ndarray  # shape: (n_samples,), float32
    duration_sec: float
    original_lufs: float
    sha256: str


def compute_file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_audio(
    path: Path | str,
    target_sr: int = 44100,
    target_lufs: float = -14.0,
    normalize_loudness: bool = True,
) -> AudioTrack:
    """Loads any WAV/FLAC/MP3 audio file into canonical 44.1 kHz stereo+mono float32."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    sha256 = compute_file_sha256(p)

    try:
        data, sr = sf.read(str(p), always_2d=True, dtype="float32")
        # soundfile returns (n_samples, n_channels) -> transpose to (n_channels, n_samples)
        audio = data.T
    except Exception:
        # Fallback for mp3/m4a/aac via librosa/audioread/ffmpeg
        try:
            audio, sr = librosa.load(str(p), sr=None, mono=False, dtype=np.float32)
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo decodificar '{p.name}' ({exc}). "
                "Para archivos MP3/M4A/AAC/MP4 instala FFmpeg (en Windows: `winget install Gyan.FFmpeg`) "
                "o conviértelo a WAV/FLAC."
            ) from exc
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]

    # Ensure exactly 2 channels (stereo)
    if audio.shape[0] == 1:
        stereo = np.vstack([audio[0], audio[0]])
    elif audio.shape[0] > 2:
        stereo = audio[:2]
    else:
        stereo = audio

    # High-quality resampling via soxr
    if sr != target_sr:
        ch0 = soxr.resample(stereo[0], sr, target_sr, quality="HQ")
        ch1 = soxr.resample(stereo[1], sr, target_sr, quality="HQ")
        stereo = np.vstack([ch0, ch1]).astype(np.float32)
        sr = target_sr
    else:
        stereo = stereo.astype(np.float32, copy=False)

    # Measure integrated LUFS (ITU-R BS.1770-4)
    meter = pyln.Meter(sr)
    try:
        # pyloudnorm expects (n_samples, n_channels)
        orig_lufs = float(meter.integrated_loudness(stereo.T))
        if not np.isfinite(orig_lufs):
            orig_lufs = -70.0
    except Exception:
        orig_lufs = -23.0

    if normalize_loudness and orig_lufs > -65.0:
        gain_db = target_lufs - orig_lufs
        gain_lin = float(10.0 ** (gain_db / 20.0))
        stereo_norm = stereo * gain_lin
        # Prevent hard digital clipping while preserving relative level if peak > 0.99
        peak = float(np.max(np.abs(stereo_norm))) + 1e-12
        if peak > 0.99:
            stereo_norm = stereo_norm * (0.99 / peak)
        stereo = stereo_norm.astype(np.float32)

    mono = np.mean(stereo, axis=0).astype(np.float32)
    duration_sec = float(mono.shape[0] / sr)

    return AudioTrack(
        path=p,
        sr=sr,
        stereo=stereo,
        mono=mono,
        duration_sec=duration_sec,
        original_lufs=round(orig_lufs, 2),
        sha256=sha256,
    )
