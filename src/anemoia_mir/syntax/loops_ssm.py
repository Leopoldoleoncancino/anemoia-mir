"""Self-Similarity Matrix (SSM), loop recurrence, glitches, and teleology dissolution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anemoia_mir.alignment.cqt_features import CQTFeatures, stack_context
from anemoia_mir.alignment.path_sdtw import AlignmentResult
from anemoia_mir.schemas import StructureRhythmMetrics


@dataclass(slots=True)
class SSMAnalysisResult:
    ssm_orig: np.ndarray
    ssm_vw: np.ndarray
    metrics: StructureRhythmMetrics


def _downsample_features(feat: np.ndarray, max_frames: int = 320) -> np.ndarray:
    n = feat.shape[1]
    if n <= max_frames:
        return feat
    idx = np.linspace(0, n - 1, max_frames, dtype=int)
    return feat[:, idx]


def compute_ssm(cqt: CQTFeatures, max_frames: int = 320) -> np.ndarray:
    """Computes cosine Self-Similarity Matrix from context-stacked 12-bin chroma."""
    ctx = stack_context(cqt.chroma_12, context_frames=3)
    ds = _downsample_features(ctx, max_frames=max_frames)
    ssm = np.clip(ds.T @ ds, 0.0, 1.0).astype(np.float32)
    return ssm


def _checkerboard_novelty_mean(ssm: np.ndarray, half_size: int = 8) -> float:
    """Foote (2000) checkerboard kernel novelty score summarizing structural progression."""
    n = ssm.shape[0]
    k = min(half_size, max(2, n // 10))
    if n < 2 * k + 1:
        return 0.0
    # Build Gaussian-tapered checkerboard kernel
    grid = np.arange(-k, k + 1, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    gauss = np.exp(-(xx**2 + yy**2) / (2.0 * (k / 2.0) ** 2))
    checker = np.where((xx * yy) >= 0, 1.0, -1.0) * gauss
    checker /= np.sum(np.abs(checker)) + 1e-8

    nov = []
    for i in range(k, n - k):
        patch = ssm[i - k : i + k + 1, i - k : i + k + 1]
        nov.append(max(0.0, float(np.sum(patch * checker))))
    return float(np.mean(nov)) if nov else 0.0


def analyze_structure_and_loops(
    orig_cqt: CQTFeatures,
    vw_cqt: CQTFeatures,
    alignment: AlignmentResult,
    vw_duration_sec: float,
    onset_orig: float,
    onset_vw: float,
    onset_delta_pct: float,
    micro_glitch_max_sec: float = 1.0,
) -> SSMAnalysisResult:
    """Quantifies loop stasis, abrupt cuts, micro-glitches, and teleological dissolution."""
    ssm_orig = compute_ssm(orig_cqt)
    ssm_vw = compute_ssm(vw_cqt)

    nov_orig = _checkerboard_novelty_mean(ssm_orig)
    nov_vw = _checkerboard_novelty_mean(ssm_vw)
    ssm_novelty_ratio = float(nov_vw / max(nov_orig, 1e-4))

    segs = alignment.segments
    if not segs:
        metrics = StructureRhythmMetrics(
            loop_recurrence_ratio=0.0,
            max_consecutive_loop_repeats=0,
            mean_segment_duration_sec=0.0,
            abrupt_cuts_per_minute=0.0,
            micro_glitches_count=0,
            micro_glitch_max_sec=0.0,
            onset_sharpness_orig=onset_orig,
            onset_sharpness_vw=onset_vw,
            onset_sharpness_delta_pct=onset_delta_pct,
            ssm_novelty_ratio=round(ssm_novelty_ratio, 3),
            teleology_dissolution_score=0.0,
        )
        return SSMAnalysisResult(ssm_orig=ssm_orig, ssm_vw=ssm_vw, metrics=metrics)

    # Loop recurrence ratio: fraction of Vaporwave duration spent in repeating loop clusters
    loop_dur = sum(
        (s.vw_end_sec - s.vw_start_sec) for s in segs if s.loop_cluster_id is not None
    )
    loop_recurrence_ratio = float(np.clip(loop_dur / max(vw_duration_sec, 1e-3), 0.0, 1.0))

    # Max consecutive repeats of the same loop cluster
    max_consec = 0
    cur_consec = 0
    prev_cid: str | None = None
    for s in segs:
        if s.loop_cluster_id is not None and s.loop_cluster_id == prev_cid:
            cur_consec += 1
        elif s.loop_cluster_id is not None:
            cur_consec = 1
            prev_cid = s.loop_cluster_id
        else:
            cur_consec = 0
            prev_cid = None
        if cur_consec > max_consec:
            max_consec = cur_consec

    durs = [s.vw_end_sec - s.vw_start_sec for s in segs]
    mean_seg_dur = float(np.mean(durs))

    abrupt_types = {"abrupt_loop_back", "abrupt_jump_forward", "abrupt_jump_back", "micro_glitch"}
    abrupt_count = sum(1 for s in segs if s.transition_type in abrupt_types)
    abrupt_per_min = abrupt_count / max(vw_duration_sec / 60.0, 1e-3)

    glitches = [
        (s.vw_end_sec - s.vw_start_sec)
        for s in segs
        if s.transition_type == "micro_glitch" or (s.vw_end_sec - s.vw_start_sec) <= micro_glitch_max_sec
    ]
    glitch_count = len(glitches)
    glitch_max_sec = float(max(glitches)) if glitches else 0.0

    # Teleology dissolution: measures breakdown of linear narrative progression t_orig(t_vw)
    # Combines: low source coverage (fixating on tiny slice), high loop recurrence, and abrupt cuts
    coverage_fixation = 1.0 - alignment.source_coverage_ratio
    cut_norm = float(np.clip(abrupt_per_min / 10.0, 0.0, 1.0))
    novelty_loss = float(np.clip(1.0 - ssm_novelty_ratio, 0.0, 1.0))
    teleology_dissolution = float(
        np.clip(
            0.40 * loop_recurrence_ratio
            + 0.30 * coverage_fixation
            + 0.20 * cut_norm
            + 0.10 * novelty_loss,
            0.0,
            1.0,
        )
    )

    metrics = StructureRhythmMetrics(
        loop_recurrence_ratio=round(loop_recurrence_ratio, 3),
        max_consecutive_loop_repeats=int(max_consec),
        mean_segment_duration_sec=round(mean_seg_dur, 2),
        abrupt_cuts_per_minute=round(abrupt_per_min, 2),
        micro_glitches_count=int(glitch_count),
        micro_glitch_max_sec=round(glitch_max_sec, 3),
        onset_sharpness_orig=onset_orig,
        onset_sharpness_vw=onset_vw,
        onset_sharpness_delta_pct=onset_delta_pct,
        ssm_novelty_ratio=round(ssm_novelty_ratio, 3),
        teleology_dissolution_score=round(teleology_dissolution, 3),
    )

    return SSMAnalysisResult(ssm_orig=ssm_orig, ssm_vw=ssm_vw, metrics=metrics)
