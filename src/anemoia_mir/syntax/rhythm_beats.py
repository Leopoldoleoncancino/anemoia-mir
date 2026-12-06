"""Beat/downbeat tracking (Beat This! SOTA + librosa fallback) and motor drive metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np

from anemoia_mir.alignment.path_sdtw import RawAlignedSegment
from anemoia_mir.config import cuda_stage, resolve_torch_device

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BeatGrid:
    bpm: float
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    beats_per_bar: int
    backend_used: str


def _beat_this_available() -> bool:
    try:
        import beat_this.inference  # noqa: F401

        return True
    except ImportError:
        return False


def _track_beats_beat_this(
    y_mono: np.ndarray,
    sr: int,
    device_pref: str = "auto",
    empty_cache: bool = True,
) -> BeatGrid:
    from beat_this.inference import Audio2Beats

    device = resolve_torch_device(device_pref)  # type: ignore[arg-type]
    with cuda_stage("beat_this", empty_cache=empty_cache):
        predictor = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)
        beats, downbeats = predictor(y_mono, sr)
        del predictor

    beat_times = np.asarray(beats, dtype=np.float32)
    downbeat_times = np.asarray(downbeats, dtype=np.float32)

    if len(beat_times) >= 2:
        ibi = float(np.median(np.diff(beat_times)))
        bpm = 60.0 / max(ibi, 1e-4)
    else:
        bpm = 100.0

    # Infer beats per bar (almost always 4 in City Pop)
    beats_per_bar = 4
    if len(downbeat_times) >= 2 and len(beat_times) >= 4:
        bar_dur = float(np.median(np.diff(downbeat_times)))
        ibi = float(np.median(np.diff(beat_times)))
        est = int(round(bar_dur / max(ibi, 1e-4)))
        if est in (3, 4, 6):
            beats_per_bar = est

    return BeatGrid(
        bpm=round(float(bpm), 2),
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        beats_per_bar=beats_per_bar,
        backend_used="beat_this",
    )


def _track_beats_librosa(y_mono: np.ndarray, sr: int, start_bpm: float = 105.0) -> BeatGrid:
    onset_env = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=512)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=512, start_bpm=start_bpm
    )
    bpm = float(np.atleast_1d(tempo)[0]) if len(np.atleast_1d(tempo)) else start_bpm
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512).astype(np.float32)

    if len(beat_times) >= 2:
        # Refine BPM from median inter-beat interval
        ibi = float(np.median(np.diff(beat_times)))
        if 0.25 <= ibi <= 1.5:
            bpm = 60.0 / ibi
    elif bpm <= 0:
        bpm = start_bpm

    # Estimate 4/4 downbeat phase by maximizing onset strength every 4 beats
    beats_per_bar = 4
    if len(beat_times) >= 4:
        beat_strengths = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
        best_phase = int(
            np.argmax([np.mean(beat_strengths[p::beats_per_bar]) for p in range(beats_per_bar)])
        )
        downbeat_times = beat_times[best_phase::beats_per_bar]
    else:
        downbeat_times = beat_times[:1]

    return BeatGrid(
        bpm=round(float(bpm), 2),
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        beats_per_bar=beats_per_bar,
        backend_used="librosa",
    )


def extract_beat_grid(
    y_mono: np.ndarray,
    sr: int,
    backend: str = "auto",
    start_bpm: float = 105.0,
    device_pref: str = "auto",
    empty_cache: bool = True,
) -> BeatGrid:
    use_bt = (backend == "beat_this") or (backend == "auto" and _beat_this_available())
    if use_bt:
        try:
            return _track_beats_beat_this(
                y_mono, sr, device_pref=device_pref, empty_cache=empty_cache
            )
        except Exception as exc:
            logger.warning("Beat This! failed (%s); falling back to librosa.", exc)
    return _track_beats_librosa(y_mono, sr, start_bpm=start_bpm)


def format_bar_beat_span(t_start: float, t_end: float, grid: BeatGrid) -> str:
    """Converts [t_start, t_end] in seconds into musical 'bar.beat-bar.beat' string."""
    if len(grid.beat_times) < 2:
        return f"{t_start:.1f}s-{t_end:.1f}s"

    def _to_bb(t: float) -> str:
        idx = int(np.argmin(np.abs(grid.beat_times - t)))
        if len(grid.downbeat_times) >= 1:
            # Find offset of first downbeat in beat_times
            first_db_idx = int(np.argmin(np.abs(grid.beat_times - grid.downbeat_times[0])))
            rel = idx - first_db_idx
        else:
            rel = idx
        bpb = max(1, grid.beats_per_bar)
        if rel < 0:
            return f"0.{bpb + (rel % bpb)}"
        bar = (rel // bpb) + 1
        beat = (rel % bpb) + 1
        return f"{bar}.{beat}"

    return f"{_to_bb(t_start)}-{_to_bb(t_end)}"


def compute_onset_sharpness_delta(
    drums_orig: np.ndarray,
    drums_vw: np.ndarray,
    sr: int,
    segments: list[RawAlignedSegment],
) -> tuple[float, float, float]:
    """
    Measures rhythmic transient sharpness (onset peak-to-mean / crest ratio) on aligned segments.
    Vaporwave slowdown + low-pass + reverb strongly blunts percussive attack (motor inhibition).
    """

    def _sharpness(y: np.ndarray) -> float:
        if len(y) < 2048:
            return 0.0
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
        mean_val = float(np.mean(env)) + 1e-8
        p95 = float(np.percentile(env, 95))
        return p95 / mean_val

    if not segments:
        s_o = _sharpness(drums_orig)
        s_v = _sharpness(drums_vw)
    else:
        orig_vals, vw_vals = [], []
        for seg in segments:
            o0, o1 = int(seg.orig_start_sec * sr), int(seg.orig_end_sec * sr)
            v0, v1 = int(seg.vw_start_sec * sr), int(seg.vw_end_sec * sr)
            o_clip = drums_orig[max(0, o0) : min(len(drums_orig), o1)]
            v_clip = drums_vw[max(0, v0) : min(len(drums_vw), v1)]
            if len(o_clip) >= 4096 and len(v_clip) >= 4096:
                orig_vals.append(_sharpness(o_clip))
                vw_vals.append(_sharpness(v_clip))
        s_o = float(np.median(orig_vals)) if orig_vals else _sharpness(drums_orig)
        s_v = float(np.median(vw_vals)) if vw_vals else _sharpness(drums_vw)

    delta_pct = ((s_v - s_o) / max(s_o, 1e-6)) * 100.0
    return round(s_o, 3), round(s_v, 3), round(float(delta_pct), 2)
