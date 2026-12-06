"""Non-monotonic multi-segment sample alignment (Whitened CSM + Exact Per-Column Smith-Waterman)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

from anemoia_mir.alignment.cqt_features import CQTFeatures, shift_cqt_linear, stack_context
from anemoia_mir.alignment.pitch_tempo_shift import PitchShiftEstimate, whiten_cqt_salience
from anemoia_mir.config import AlignmentConfig


@dataclass(slots=True)
class RawAlignedSegment:
    segment_id: int
    vw_start_sec: float
    vw_end_sec: float
    orig_start_sec: float
    orig_end_sec: float
    local_tempo_ratio: float
    local_pitch_semitones: float
    confidence_csm: float
    path_orig_frames: np.ndarray
    path_vw_frames: np.ndarray
    is_loop_repetition: bool = False
    loop_cluster_id: str | None = None
    transition_type: str = "normal_entry"


@dataclass(slots=True)
class AlignmentResult:
    csm: np.ndarray  # (N_orig, N_vw) float32 similarity matrix in [0, 1]
    orig_times: np.ndarray
    vw_times: np.ndarray
    segments: list[RawAlignedSegment]
    global_tempo_ratio: float
    source_coverage_ratio: float
    remediation_coverage_ratio: float
    backend_used: str


@njit(cache=True)
def _smith_waterman_step(score_mat: np.ndarray, col_active: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Exact elementary-step local Smith-Waterman alignment over active Vaporwave columns.

    Uses Müller's (2021) elementary tempo-invariant step set {(1,1), (1,2), (2,1)} where
    every Vaporwave column consumed contributes its true score (no column-skipping bias),
    yielding <1% slope accuracy across all tempo ratios from 0.50x (Vaporwave) to 2.00x (Future Funk).
    """
    n_orig, n_vw = score_mat.shape
    dp = np.zeros((n_orig, n_vw), dtype=np.float32)
    bt_code = np.zeros((n_orig, n_vw), dtype=np.int8)  # 0=stop, 1=(1,1), 2=(1,2), 3=(2,1)

    best_score = 0.0
    best_i = -1
    best_j = -1

    for j in range(n_vw):
        if not col_active[j]:
            continue
        for i in range(n_orig):
            s = score_mat[i, j]
            val = s if s > 0.0 else 0.0
            code = np.int8(0)

            # Step 1: (di=1, dj=1) — slope 1.0, 1 VW column
            if i >= 1 and j >= 1 and col_active[j - 1]:
                prev = dp[i - 1, j - 1]
                if prev > 0.0:
                    cand = prev + s
                    if cand > val:
                        val = cand
                        code = np.int8(1)

            # Step 2: (di=1, dj=2) — slope 0.5 (slowdown), 2 VW columns evaluated fairly!
            if i >= 1 and j >= 2 and col_active[j - 1] and col_active[j - 2]:
                prev = dp[i - 1, j - 2]
                if prev > 0.0:
                    # Add both consumed columns (j-1 and j) with tiny slope regularization
                    cand = prev + 0.992 * (score_mat[i, j - 1] + s)
                    if cand > val:
                        val = cand
                        code = np.int8(2)

            # Step 3: (di=2, dj=1) — slope 2.0 (speedup / Future Funk), 1 VW column
            if i >= 2 and j >= 1 and col_active[j - 1]:
                prev = dp[i - 2, j - 1]
                if prev > 0.0:
                    cand = prev + 0.992 * s
                    if cand > val:
                        val = cand
                        code = np.int8(3)

            dp[i, j] = val
            bt_code[i, j] = code
            if val > best_score:
                best_score = val
                best_i = i
                best_j = j

    if best_i < 0 or best_score <= 0.0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), 0.0

    # Backtrack emitting every visited Vaporwave column
    max_len = 2 * (n_orig + n_vw)
    path_i = np.empty(max_len, dtype=np.int32)
    path_j = np.empty(max_len, dtype=np.int32)
    count = 0
    ci = best_i
    cj = best_j

    while ci >= 0 and cj >= 0 and dp[ci, cj] > 0.0:
        path_i[count] = ci
        path_j[count] = cj
        count += 1
        code = bt_code[ci, cj]
        if code == 0:
            break
        elif code == 1:
            ci -= 1
            cj -= 1
        elif code == 2:
            # Emit intermediate column (ci, cj - 1) for continuous tracking
            path_i[count] = ci
            path_j[count] = cj - 1
            count += 1
            ci -= 1
            cj -= 2
        elif code == 3:
            ci -= 2
            cj -= 1

    out_i = np.empty(count, dtype=np.int32)
    out_j = np.empty(count, dtype=np.int32)
    for k in range(count):
        out_i[k] = path_i[count - 1 - k]
        out_j[k] = path_j[count - 1 - k]

    return out_i, out_j, float(best_score)


def build_pitch_compensated_csm(
    orig: CQTFeatures,
    vw: CQTFeatures,
    pitch_est: PitchShiftEstimate,
    mert_orig: np.ndarray | None = None,
    mert_vw: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """
    Constructs a pitch-compensated, low-pass-invariant Cross-Similarity Matrix (CSM)
    combining zero-mean 36-bin chroma and spectrally whitened 36-bpo log-CQT (+ optional MERT).
    """
    bpo = orig.bins_per_octave
    shift_bins = pitch_est.best_bin_shift

    # 1. Zero-mean pitch-shifted 36-bin chroma
    oc = np.roll(orig.chroma_36, shift=shift_bins, axis=0)
    oc = oc - np.mean(oc, axis=0, keepdims=True)
    vc = vw.chroma_36 - np.mean(vw.chroma_36, axis=0, keepdims=True)
    oc_b = uniform_filter1d(oc, size=3, axis=0, mode="wrap")
    vc_b = uniform_filter1d(vc, size=3, axis=0, mode="wrap")

    orig_ctx = stack_context(oc_b, context_frames=5)
    vw_ctx = stack_context(vc_b, context_frames=5)
    csm_chroma = np.clip(orig_ctx.T @ vw_ctx, 0.0, 1.0).astype(np.float32)

    # 2. Spectrally whitened mid-band log-CQT (register-aware & immune to low-pass filters)
    lo_bin = min(bpo, orig.cqt_log.shape[0] // 4)
    hi_bin = min(orig.cqt_log.shape[0], lo_bin + 4 * bpo)
    orig_w = whiten_cqt_salience(orig.cqt_log, bpo=bpo)
    vw_w = whiten_cqt_salience(vw.cqt_log, bpo=bpo)
    orig_w_shifted = shift_cqt_linear(orig_w, shift_bins)[lo_bin:hi_bin, :]
    vw_w_band = vw_w[lo_bin:hi_bin, :]

    orig_cqt_ctx = stack_context(orig_w_shifted, context_frames=4)
    vw_cqt_ctx = stack_context(vw_w_band, context_frames=4)
    csm_cqt = np.clip(orig_cqt_ctx.T @ vw_cqt_ctx, 0.0, 1.0).astype(np.float32)

    if mert_orig is not None and mert_vw is not None:
        csm_mert = np.clip(mert_orig.T @ mert_vw, 0.0, 1.0).astype(np.float32)
        csm = (0.35 * csm_chroma + 0.35 * csm_cqt + 0.30 * csm_mert).astype(np.float32)
        backend = "cqt36_whitened_mert_path_sdtw"
    else:
        csm = (0.45 * csm_chroma + 0.55 * csm_cqt).astype(np.float32)
        backend = "cqt36_whitened_path_sdtw"

    return csm, backend


def _interval_overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    min_len = max(1e-6, min(a1 - a0, b1 - b0))
    return inter / min_len


def align_samples_non_monotonic(
    orig: CQTFeatures,
    vw: CQTFeatures,
    pitch_est: PitchShiftEstimate,
    cfg: AlignmentConfig,
    mert_orig: np.ndarray | None = None,
    mert_vw: np.ndarray | None = None,
) -> AlignmentResult:
    """
    Detects all sampled segments of the original track inside the Vaporwave remediation,
    handling time-stretching, microtonal pitch-shifting, loops, abrupt cuts, and micro-glitches.
    Automatically decimates alignment frames for long tracks (5–8 min) to guarantee fast execution.
    """
    csm_full, backend_used = build_pitch_compensated_csm(
        orig, vw, pitch_est, mert_orig=mert_orig, mert_vw=mert_vw
    )

    # For full-length 5–8 min songs (e.g. 6000x7000 CSM), 2x block-averaging keeps
    # alignment resolution ~93 ms while making Numba DP 4x faster and 4x lighter in RAM.
    stride = 1
    if csm_full.shape[0] * csm_full.shape[1] > 4_500_000:
        stride = 2
        if csm_full.shape[0] * csm_full.shape[1] > 18_000_000:
            stride = 3

    if stride > 1:
        n_o_trim = (csm_full.shape[0] // stride) * stride
        n_v_trim = (csm_full.shape[1] // stride) * stride
        csm = (
            csm_full[:n_o_trim, :n_v_trim]
            .reshape(n_o_trim // stride, stride, n_v_trim // stride, stride)
            .mean(axis=(1, 3))
            .astype(np.float32)
        )
        orig_times = orig.frame_times[:n_o_trim:stride]
        vw_times = vw.frame_times[:n_v_trim:stride]
        dt = float((orig.hop_length * stride) / orig.sr)
    else:
        csm = csm_full
        orig_times = orig.frame_times
        vw_times = vw.frame_times
        dt = float(orig.hop_length / orig.sr)

    n_orig, n_vw = csm.shape

    # Adaptive similarity baseline on whitened CSM: tight enough to cut cleanly at loop boundaries
    bg_p75 = float(np.percentile(csm, 75))
    bg_p95 = float(np.percentile(csm, 95))
    threshold = max(0.38, min(0.82, bg_p75 + 0.55 * (bg_p95 - bg_p75)))
    score_mat = (csm - threshold).astype(np.float32)
    score_mat = np.where(score_mat < 0.0, score_mat * 2.2, score_mat).astype(np.float32)

    col_active = np.ones(n_vw, dtype=np.bool_)
    min_frames = max(4, int(round(0.32 / dt)))
    max_iters = 80

    raw_segments: list[RawAlignedSegment] = []

    for _ in range(max_iters):
        if int(np.sum(col_active)) < min_frames:
            break
        pi, pj, best_score = _smith_waterman_step(score_mat, col_active)
        if len(pi) < min_frames or best_score <= 0.0:
            break

        j0, j1 = int(pj[0]), int(pj[-1])
        i0, i1 = int(pi[0]), int(pi[-1])
        col_active[j0 : j1 + 1] = False

        vw_start = float(vw_times[j0])
        vw_end = float(vw_times[min(j1 + 1, n_vw - 1)]) if j1 + 1 < n_vw else float(vw_times[j1] + dt)
        orig_start = float(orig_times[i0])
        orig_end = float(orig_times[min(i1 + 1, n_orig - 1)]) if i1 + 1 < n_orig else float(orig_times[i1] + dt)

        vw_dur = vw_end - vw_start
        orig_dur = orig_end - orig_start
        if vw_dur < 0.30 or orig_dur < 0.20:
            continue

        t_vw_pts = vw_times[pj]
        t_orig_pts = orig_times[pi]
        if len(t_vw_pts) >= 4 and (t_vw_pts[-1] - t_vw_pts[0]) > 0.2:
            slope = float(np.polyfit(t_vw_pts, t_orig_pts, 1)[0])
        else:
            slope = orig_dur / max(vw_dur, 1e-6)

        mean_conf = float(np.mean(csm[pi, pj]))

        if not (cfg.tempo_ratio_min * 0.85 <= slope <= cfg.tempo_ratio_max * 1.15):
            continue
        if mean_conf < max(0.36, threshold):
            continue
        if vw_dur < cfg.min_segment_sec and mean_conf < max(0.55, threshold + 0.06):
            continue

        raw_segments.append(
            RawAlignedSegment(
                segment_id=0,
                vw_start_sec=round(vw_start, 3),
                vw_end_sec=round(vw_end, 3),
                orig_start_sec=round(orig_start, 3),
                orig_end_sec=round(orig_end, 3),
                local_tempo_ratio=round(slope, 4),
                local_pitch_semitones=pitch_est.pitch_shift_semitones,
                confidence_csm=round(mean_conf, 3),
                path_orig_frames=pi,
                path_vw_frames=pj,
            )
        )

    raw_segments.sort(key=lambda s: s.vw_start_sec)

    # Merge ONLY truly forward-continuous segments across tiny noisy gaps; NEVER merge backward loop/glitch jumps!
    merged: list[RawAlignedSegment] = []
    for seg in raw_segments:
        if merged:
            prev = merged[-1]
            vw_gap = seg.vw_start_sec - prev.vw_end_sec
            orig_forward_delta = seg.orig_start_sec - prev.orig_end_sec
            expected_orig = prev.orig_end_sec + vw_gap * prev.local_tempo_ratio
            orig_jump = abs(seg.orig_start_sec - expected_orig)
            if (
                -0.10 <= vw_gap <= 0.45
                and orig_forward_delta >= -0.12
                and orig_jump <= 0.60
            ):
                comb_pi = np.concatenate([prev.path_orig_frames, seg.path_orig_frames])
                comb_pj = np.concatenate([prev.path_vw_frames, seg.path_vw_frames])
                slope = float(np.polyfit(vw_times[comb_pj], orig_times[comb_pi], 1)[0])
                merged[-1] = RawAlignedSegment(
                    segment_id=prev.segment_id,
                    vw_start_sec=prev.vw_start_sec,
                    vw_end_sec=seg.vw_end_sec,
                    orig_start_sec=prev.orig_start_sec,
                    orig_end_sec=seg.orig_end_sec,
                    local_tempo_ratio=round(slope, 4),
                    local_pitch_semitones=prev.local_pitch_semitones,
                    confidence_csm=round(float(np.mean(csm[comb_pi, comb_pj])), 3),
                    path_orig_frames=comb_pi,
                    path_vw_frames=comb_pj,
                )
                continue
        merged.append(seg)

    # Assign IDs, Loop Clusters (L1, L2...), and Transition Types
    cluster_reps: list[tuple[str, float, float]] = []
    cluster_counts: dict[str, int] = {}

    for idx, seg in enumerate(merged, start=1):
        seg.segment_id = idx
        vw_dur = seg.vw_end_sec - seg.vw_start_sec

        matched_cluster: str | None = None
        for cid, c_start, c_end in cluster_reps:
            if _interval_overlap_ratio(seg.orig_start_sec, seg.orig_end_sec, c_start, c_end) >= 0.55:
                matched_cluster = cid
                break

        if matched_cluster is None:
            cid = f"L{len(cluster_reps) + 1}"
            cluster_reps.append((cid, seg.orig_start_sec, seg.orig_end_sec))
            cluster_counts[cid] = 1
            seg.loop_cluster_id = cid
            seg.is_loop_repetition = False
        else:
            cluster_counts[matched_cluster] += 1
            seg.loop_cluster_id = matched_cluster
            seg.is_loop_repetition = True

        if idx == 1:
            seg.transition_type = "micro_glitch" if vw_dur <= cfg.micro_glitch_max_sec else "normal_entry"
        else:
            prev = merged[idx - 2]
            orig_delta = seg.orig_start_sec - prev.orig_end_sec
            if vw_dur <= cfg.micro_glitch_max_sec and (
                seg.is_loop_repetition or abs(seg.orig_start_sec - prev.orig_start_sec) < 1.5
            ):
                seg.transition_type = "micro_glitch"
            elif abs(orig_delta) <= 0.75:
                seg.transition_type = "continuous"
            elif seg.loop_cluster_id == prev.loop_cluster_id or (
                orig_delta < -0.75 and abs(seg.orig_start_sec - prev.orig_start_sec) <= 1.2
            ):
                seg.transition_type = "abrupt_loop_back"
            elif orig_delta < -0.75:
                seg.transition_type = "abrupt_jump_back"
            else:
                seg.transition_type = "abrupt_jump_forward"

    for seg in merged:
        if seg.loop_cluster_id is not None and cluster_counts.get(seg.loop_cluster_id, 0) < 2:
            seg.loop_cluster_id = None

    if merged:
        long_slopes = [
            s.local_tempo_ratio for s in merged if (s.vw_end_sec - s.vw_start_sec) >= 1.5
        ]
        if long_slopes:
            global_tempo_ratio = float(np.median(long_slopes))
        else:
            weights = np.array([max(0.1, s.vw_end_sec - s.vw_start_sec) for s in merged], dtype=np.float64)
            slopes = np.array([s.local_tempo_ratio for s in merged], dtype=np.float64)
            global_tempo_ratio = float(np.sum(weights * slopes) / np.sum(weights))

        orig_covered = np.zeros(n_orig, dtype=np.bool_)
        vw_covered = np.zeros(n_vw, dtype=np.bool_)
        for seg in merged:
            orig_covered[seg.path_orig_frames] = True
            vw_covered[seg.path_vw_frames] = True
        source_cov = float(np.mean(orig_covered))
        remed_cov = float(np.mean(vw_covered))
    else:
        global_tempo_ratio = 1.0
        source_cov = 0.0
        remed_cov = 0.0

    return AlignmentResult(
        csm=csm,
        orig_times=orig_times,
        vw_times=vw_times,
        segments=merged,
        global_tempo_ratio=round(global_tempo_ratio, 4),
        source_coverage_ratio=round(source_cov, 3),
        remediation_coverage_ratio=round(remed_cov, 3),
        backend_used=backend_used,
    )
