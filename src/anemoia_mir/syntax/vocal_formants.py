"""Vocal F0 contour (torchcrepe/pYIN) & formant shift (Parselmouth/LPC) for depersonalization analysis."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np

from anemoia_mir.alignment.path_sdtw import RawAlignedSegment
from anemoia_mir.config import cuda_stage, resolve_torch_device
from anemoia_mir.schemas import MelodyVoiceMetrics

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VocalContour:
    times: np.ndarray
    f0_hz: np.ndarray  # NaN for unvoiced frames
    voiced_mask: np.ndarray


def _torchcrepe_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchcrepe  # noqa: F401

        return True
    except ImportError:
        return False


def _parselmouth_available() -> bool:
    try:
        import parselmouth  # noqa: F401

        return True
    except ImportError:
        return False


def extract_vocal_f0(
    y_vocals: np.ndarray,
    sr: int,
    backend: str = "auto",
    device_pref: str = "auto",
    empty_cache: bool = True,
) -> VocalContour:
    """Extracts vocal F0 contour using torchcrepe (GPU) or librosa.pyin (CPU)."""
    use_crepe = (backend == "torchcrepe") or (backend == "auto" and _torchcrepe_available())

    if use_crepe:
        try:
            import soxr
            import torch
            import torchcrepe

            device = resolve_torch_device(device_pref)  # type: ignore[arg-type]
            crepe_sr = 16000
            y16 = soxr.resample(y_vocals, sr, crepe_sr, quality="HQ").astype(np.float32)
            hop = 320  # 20 ms

            with cuda_stage("torchcrepe", empty_cache=empty_cache):
                audio_t = torch.from_numpy(y16).unsqueeze(0).to(device)
                f0, periodicity = torchcrepe.predict(
                    audio_t,
                    crepe_sr,
                    hop_length=hop,
                    fmin=75.0,
                    fmax=950.0,
                    model="tiny",
                    batch_size=1024,
                    device=device,
                    return_periodicity=True,
                )
                f0_np = f0.squeeze(0).cpu().numpy()
                per_np = periodicity.squeeze(0).cpu().numpy()
                del audio_t, f0, periodicity

            voiced = per_np >= 0.45
            f0_clean = np.where(voiced, f0_np, np.nan).astype(np.float32)
            times = (np.arange(len(f0_clean)) * (hop / crepe_sr)).astype(np.float32)
            return VocalContour(times=times, f0_hz=f0_clean, voiced_mask=voiced)
        except Exception as exc:
            logger.warning("torchcrepe failed (%s); falling back to pYIN.", exc)

    # Fast CPU fallback: downsample to 16 kHz, 32 ms hop
    target_sr = 16000
    y_ds = librosa.resample(y_vocals, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y_vocals
    hop = 512
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_ds,
        fmin=75.0,
        fmax=950.0,
        sr=target_sr,
        hop_length=hop,
        frame_length=1024,
    )
    voiced = np.asarray(voiced_flag, dtype=bool) & (np.asarray(voiced_probs) >= 0.40)
    f0_clean = np.where(voiced, f0, np.nan).astype(np.float32)
    times = librosa.frames_to_time(np.arange(len(f0_clean)), sr=target_sr, hop_length=hop).astype(
        np.float32
    )
    return VocalContour(times=times, f0_hz=f0_clean, voiced_mask=voiced)


def _estimate_formants_lpc(y: np.ndarray, sr: int, contour: VocalContour) -> tuple[float, float]:
    """Pure-NumPy/SciPy LPC formant estimator (F1, F2) on voiced frames as Parselmouth fallback."""
    target_sr = 10000
    y_ds = librosa.resample(y, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y
    # Pre-emphasis filter to flatten glottal roll-off
    y_pre = np.append(y_ds[0], y_ds[1:] - 0.97 * y_ds[:-1]) if len(y_ds) > 1 else y_ds

    voiced_idx = np.where(contour.voiced_mask)[0]
    if len(voiced_idx) == 0:
        return 500.0, 1500.0

    # Subsample up to 120 voiced frames evenly across track
    if len(voiced_idx) > 120:
        voiced_idx = voiced_idx[np.linspace(0, len(voiced_idx) - 1, 120, dtype=int)]

    win_len = int(0.030 * target_sr)  # 30 ms
    win = np.hamming(win_len)
    lpc_order = 12

    f1_list: list[float] = []
    f2_list: list[float] = []

    for idx in voiced_idx:
        center = int(contour.times[idx] * target_sr)
        start = center - win_len // 2
        if start < 0 or start + win_len > len(y_pre):
            continue
        frame = y_pre[start : start + win_len] * win
        if float(np.sqrt(np.mean(frame**2))) < 1e-4:
            continue
        try:
            a = librosa.lpc(frame.astype(np.float64), order=lpc_order)
            roots = np.roots(a)
            roots = roots[np.imag(roots) >= 0.01]
            angs = np.arctan2(np.imag(roots), np.real(roots))
            freqs = angs * (target_sr / (2.0 * np.pi))
            bws = -0.5 * (target_sr / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-12)
            # Keep valid vocal tract resonances
            valid = sorted(
                [float(f) for f, bw in zip(freqs, bws, strict=True) if 180.0 <= f <= 3500.0 and bw < 450.0]
            )
            if len(valid) >= 2:
                f1_list.append(valid[0])
                f2_list.append(valid[1])
        except Exception:
            continue

    f1 = float(np.median(f1_list)) if f1_list else 500.0
    f2 = float(np.median(f2_list)) if f2_list else 1500.0
    return f1, f2


def extract_median_formants(
    y_vocals: np.ndarray,
    sr: int,
    contour: VocalContour,
    backend: str = "auto",
) -> tuple[float, float]:
    """Extracts median vocal tract formants F1 and F2 (Hz) using Praat/Parselmouth or LPC."""
    use_praat = (backend == "parselmouth") or (backend == "auto" and _parselmouth_available())
    if use_praat:
        try:
            import parselmouth

            snd = parselmouth.Sound(y_vocals.astype(np.float64), sampling_frequency=sr)
            formant = snd.to_formant_burg(time_step=0.02, max_number_of_formants=5, maximum_formant=5500.0)
            voiced_times = contour.times[contour.voiced_mask]
            if len(voiced_times) > 200:
                voiced_times = voiced_times[np.linspace(0, len(voiced_times) - 1, 200, dtype=int)]
            f1s, f2s = [], []
            for t in voiced_times:
                v1 = formant.get_value_at_time(1, float(t))
                v2 = formant.get_value_at_time(2, float(t))
                if np.isfinite(v1) and np.isfinite(v2) and 150.0 <= v1 <= 1400.0 and 500.0 <= v2 <= 3500.0:
                    f1s.append(float(v1))
                    f2s.append(float(v2))
            if f1s and f2s:
                return float(np.median(f1s)), float(np.median(f2s))
        except Exception as exc:
            logger.warning("Parselmouth formant extraction failed (%s); using LPC fallback.", exc)

    return _estimate_formants_lpc(y_vocals, sr, contour)


def analyze_melody_and_voice(
    vocals_orig: np.ndarray,
    vocals_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
    f0_backend: str = "auto",
    formant_backend: str = "auto",
    device_pref: str = "auto",
    empty_cache: bool = True,
    global_pitch_hint_st: float | None = None,
) -> tuple[MelodyVoiceMetrics, VocalContour, VocalContour]:
    """
    Analyzes vocal pitch shift, formant lowering (varispeed depersonalization),
    and intra-phrase melodic cuts (Stay With Me / Plastic Love vocal chopping).
    """
    c_orig = extract_vocal_f0(
        vocals_orig, sr, backend=f0_backend, device_pref=device_pref, empty_cache=empty_cache
    )
    c_vw = extract_vocal_f0(
        vocals_vw, sr, backend=f0_backend, device_pref=device_pref, empty_cache=empty_cache
    )

    valid_orig = c_orig.f0_hz[np.isfinite(c_orig.f0_hz)]
    valid_vw = c_vw.f0_hz[np.isfinite(c_vw.f0_hz)]

    f0_orig_med = float(np.median(valid_orig)) if len(valid_orig) else 220.0
    f0_vw_med = float(np.median(valid_vw)) if len(valid_vw) else 220.0

    # Paired segment-wise vocal F0 delta (eliminates bias when remix only loops a high/low chorus!)
    seg_shifts: list[float] = []
    for seg in segments:
        om = (c_orig.times >= seg.orig_start_sec) & (c_orig.times <= seg.orig_end_sec) & np.isfinite(c_orig.f0_hz)
        vm = (c_vw.times >= seg.vw_start_sec) & (c_vw.times <= seg.vw_end_sec) & np.isfinite(c_vw.f0_hz)
        if int(np.sum(om)) >= 5 and int(np.sum(vm)) >= 5:
            st = 12.0 * float(np.log2(float(np.median(c_vw.f0_hz[vm])) / float(np.median(c_orig.f0_hz[om]))))
            if -14.0 <= st <= 14.0:
                seg_shifts.append(st)

    if seg_shifts:
        f0_shift_st = float(np.median(seg_shifts))
    else:
        f0_shift_st = float(12.0 * np.log2(max(f0_vw_med, 20.0) / max(f0_orig_med, 20.0)))

    # Guard against octave errors in pYIN when harmonic CQT pitch shift is known
    if global_pitch_hint_st is not None and abs(f0_shift_st - global_pitch_hint_st) > 7.5:
        for oct_corr in (-12.0, 12.0):
            if abs((f0_shift_st + oct_corr) - global_pitch_hint_st) < 3.5:
                f0_shift_st += oct_corr
                break

    f1_orig, f2_orig = extract_median_formants(vocals_orig, sr, c_orig, backend=formant_backend)
    f1_vw, f2_vw = extract_median_formants(vocals_vw, sr, c_vw, backend=formant_backend)

    f1_shift_pct = ((f1_vw - f1_orig) / max(f1_orig, 1.0)) * 100.0
    f2_shift_pct = ((f2_vw - f2_orig) / max(f2_orig, 1.0)) * 100.0

    # Intra-phrase cuts: count segment boundaries that slice right through active voiced singing
    intra_phrase_cuts = 0
    for seg in segments:
        if seg.transition_type == "continuous":
            continue
        # Check if original vocal was actively voiced across the cut boundary orig_end_sec
        mask = (c_orig.times >= seg.orig_end_sec - 0.15) & (c_orig.times <= seg.orig_end_sec + 0.15)
        if np.any(mask) and float(np.mean(c_orig.voiced_mask[mask])) >= 0.5:
            intra_phrase_cuts += 1

    melodic_frag = float(
        np.clip(intra_phrase_cuts / max(len(segments), 1), 0.0, 1.0)
    ) if segments else 0.0

    # Vocal depersonalization index:
    # Strong downward F0 shift + proportional downward F1/F2 formant shift + vocal chopping
    down_f0 = float(np.clip(-f0_shift_st / 5.0, 0.0, 1.0))
    down_formants = float(np.clip(-(0.5 * f1_shift_pct + 0.5 * f2_shift_pct) / 22.0, 0.0, 1.0))
    depers = float(np.clip(0.45 * down_f0 + 0.35 * down_formants + 0.20 * melodic_frag, 0.0, 1.0))

    metrics = MelodyVoiceMetrics(
        vocal_f0_orig_median_hz=round(f0_orig_med, 1),
        vocal_f0_vw_median_hz=round(f0_vw_med, 1),
        vocal_f0_shift_semitones=round(f0_shift_st, 2),
        formant_f1_orig_hz=round(f1_orig, 1),
        formant_f1_vw_hz=round(f1_vw, 1),
        formant_f1_shift_pct=round(float(f1_shift_pct), 2),
        formant_f2_orig_hz=round(f2_orig, 1),
        formant_f2_vw_hz=round(f2_vw, 1),
        formant_f2_shift_pct=round(float(f2_shift_pct), 2),
        vocal_depersonalization_index=round(depers, 3),
        intra_phrase_cuts_count=int(intra_phrase_cuts),
        melodic_fragmentation_index=round(melodic_frag, 3),
    )
    return metrics, c_orig, c_vw
