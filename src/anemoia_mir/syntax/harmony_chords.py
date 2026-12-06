"""City Pop chord recognition (72-chord 7th vocabulary + Viterbi HMM) & Meyer pre-cadential truncation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anemoia_mir.alignment.cqt_features import CQTFeatures
from anemoia_mir.alignment.path_sdtw import RawAlignedSegment
from anemoia_mir.schemas import HarmonyExpectationMetrics
from anemoia_mir.syntax.rhythm_beats import BeatGrid

PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Temperley (1999) key profiles — well suited to pop/jazz-inflected City Pop harmony
_MAJOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float32
)
_MINOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], dtype=np.float32
)


@dataclass(slots=True)
class ChordEvent:
    start_sec: float
    end_sec: float
    label: str
    root_pc: int
    quality: str
    function: str  # "T", "S", "D", or "O"


@dataclass(slots=True)
class KeyEstimate:
    tonic_pc: int
    mode: str  # "major" | "minor"
    label: str
    confidence: float


@dataclass(slots=True)
class HarmonicAnalysisResult:
    key_orig: KeyEstimate
    key_vw: KeyEstimate
    orig_chords: list[ChordEvent]
    vw_chords: list[ChordEvent]
    segment_cadence_info: dict[int, tuple[list[str], bool, str | None, str | None]]
    metrics: HarmonyExpectationMetrics


def _build_chord_templates(vocabulary: str = "sevenths") -> tuple[list[tuple[str, int, str]], np.ndarray]:
    """Builds L2-normalized pitch-class chord templates including 7th chords crucial for City Pop."""
    qualities: list[tuple[str, list[tuple[int, float]]]] = [
        ("", [(0, 1.0), (4, 0.85), (7, 0.90)]),
        ("m", [(0, 1.0), (3, 0.85), (7, 0.90)]),
    ]
    if vocabulary == "sevenths":
        qualities.extend(
            [
                ("maj7", [(0, 1.0), (4, 0.82), (7, 0.85), (11, 0.78)]),
                ("m7", [(0, 1.0), (3, 0.82), (7, 0.85), (10, 0.78)]),
                ("7", [(0, 1.0), (4, 0.82), (7, 0.82), (10, 0.80)]),
                ("m7b5", [(0, 1.0), (3, 0.82), (6, 0.82), (10, 0.78)]),
            ]
        )

    meta: list[tuple[str, int, str]] = []
    mats: list[np.ndarray] = []
    for root in range(12):
        for suffix, intervals in qualities:
            vec = np.zeros(12, dtype=np.float32)
            for iv, w in intervals:
                vec[(root + iv) % 12] = w
            vec /= np.linalg.norm(vec) + 1e-8
            meta.append((f"{PITCH_NAMES[root]}{suffix}", root, suffix or "maj"))
            mats.append(vec)
    return meta, np.vstack(mats)  # (N_chords, 12)


def estimate_key(chroma_12: np.ndarray) -> KeyEstimate:
    """Estimates musical key and mode via normalized correlation with Temperley profiles."""
    mean_c = np.mean(chroma_12, axis=1).astype(np.float32)
    mean_c = mean_c - np.mean(mean_c)
    norm_c = float(np.linalg.norm(mean_c)) + 1e-8

    maj_p = _MAJOR_PROFILE - np.mean(_MAJOR_PROFILE)
    maj_p /= np.linalg.norm(maj_p) + 1e-8
    min_p = _MINOR_PROFILE - np.mean(_MINOR_PROFILE)
    min_p /= np.linalg.norm(min_p) + 1e-8

    best_score = -2.0
    best_pc = 0
    best_mode = "major"

    for pc in range(12):
        s_maj = float(np.dot(mean_c / norm_c, np.roll(maj_p, pc)))
        if s_maj > best_score:
            best_score, best_pc, best_mode = s_maj, pc, "major"
        s_min = float(np.dot(mean_c / norm_c, np.roll(min_p, pc)))
        if s_min > best_score:
            best_score, best_pc, best_mode = s_min, pc, "minor"

    suffix = " major" if best_mode == "major" else " minor"
    return KeyEstimate(
        tonic_pc=best_pc,
        mode=best_mode,
        label=f"{PITCH_NAMES[best_pc]}{suffix}",
        confidence=round(float(np.clip(best_score, 0.0, 1.0)), 3),
    )


def _chord_function(root_pc: int, quality: str, key: KeyEstimate) -> str:
    """Maps a chord to harmonic function T (Tonic), S (Subdominant), D (Dominant) in key."""
    rel = (root_pc - key.tonic_pc) % 12
    if key.mode == "major":
        if rel in (0, 9):  # I, vi
            return "T"
        if rel in (2, 5):  # ii, IV
            return "S"
        if rel in (7, 11) or (rel == 4 and quality in ("7", "maj")):  # V, vii, III7 (secondary dom)
            return "D"
        if rel == 4:  # iii (mediant, functions ambiguously/pre-tonic in Royal Road)
            return "D"
        return "O"
    else:
        # Minor key (e.g. Plastic Love in F# minor / A major relative)
        if rel in (0, 3):  # i, III (relative major)
            return "T"
        if rel in (2, 5, 8):  # ii°, iv, VI
            return "S"
        if rel in (7, 10, 11):  # V / v7, VII, vii°
            return "D"
        return "O"


def recognize_chords(
    cqt: CQTFeatures,
    beats: BeatGrid,
    key: KeyEstimate,
    vocabulary: str = "sevenths",
    self_transition_bonus: float = 0.22,
) -> list[ChordEvent]:
    """Beat-synchronous 7th-chord recognition with Viterbi HMM smoothing."""
    meta, templates = _build_chord_templates(vocabulary)
    n_states = len(meta)

    # Aggregate 12-bin chroma over half-bar / beat windows
    if len(beats.beat_times) >= 4:
        step_times = beats.beat_times
    else:
        # Fallback: 0.5-second grid
        dur = float(cqt.frame_times[-1]) if len(cqt.frame_times) else 0.0
        step_times = np.arange(0.0, max(dur, 0.5), 0.5, dtype=np.float32)

    seg_chromas: list[np.ndarray] = []
    seg_bounds: list[tuple[float, float]] = []
    dur_total = float(cqt.frame_times[-1]) if len(cqt.frame_times) else 0.0

    for k in range(len(step_times)):
        t0 = float(step_times[k])
        t1 = float(step_times[k + 1]) if k + 1 < len(step_times) else dur_total
        if t1 <= t0:
            continue
        mask = (cqt.frame_times >= t0) & (cqt.frame_times < t1)
        if not np.any(mask):
            idx = int(np.argmin(np.abs(cqt.frame_times - t0)))
            vec = cqt.chroma_12[:, idx]
        else:
            vec = np.mean(cqt.chroma_12[:, mask], axis=1)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        seg_chromas.append(vec.astype(np.float32))
        seg_bounds.append((t0, t1))

    if not seg_chromas:
        return []

    obs = np.vstack(seg_chromas)  # (T, 12)
    # Cosine similarity emission scores (T, N_states)
    emissions = obs @ templates.T

    # Simple Viterbi decoding with self-transition persistence bonus
    n_steps = emissions.shape[0]
    dp = np.zeros((n_steps, n_states), dtype=np.float32)
    ptr = np.zeros((n_steps, n_states), dtype=np.int32)
    dp[0] = emissions[0]

    for t in range(1, n_steps):
        prev_best_idx = int(np.argmax(dp[t - 1]))
        prev_best_val = dp[t - 1, prev_best_idx]
        for s in range(n_states):
            stay_val = dp[t - 1, s] + self_transition_bonus
            switch_val = prev_best_val
            if stay_val >= switch_val:
                dp[t, s] = stay_val + emissions[t, s]
                ptr[t, s] = s
            else:
                dp[t, s] = switch_val + emissions[t, s]
                ptr[t, s] = prev_best_idx

    states = np.empty(n_steps, dtype=np.int32)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(n_steps - 2, -1, -1):
        states[t] = ptr[t + 1, states[t + 1]]

    # Merge adjacent identical chords
    events: list[ChordEvent] = []
    for k, st in enumerate(states):
        label, root_pc, qual = meta[int(st)]
        t0, t1 = seg_bounds[k]
        if events and events[-1].label == label:
            events[-1].end_sec = round(t1, 3)
        else:
            events.append(
                ChordEvent(
                    start_sec=round(t0, 3),
                    end_sec=round(t1, 3),
                    label=label,
                    root_pc=root_pc,
                    quality=qual,
                    function=_chord_function(root_pc, qual, key),
                )
            )
    return events


def _shannon_entropy_chords(chords: list[ChordEvent]) -> float:
    if not chords:
        return 0.0
    durations: dict[str, float] = {}
    total = 0.0
    for c in chords:
        d = max(0.05, c.end_sec - c.start_sec)
        durations[c.label] = durations.get(c.label, 0.0) + d
        total += d
    probs = np.array([v / total for v in durations.values()], dtype=np.float64)
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


def _detect_city_pop_patterns(chords: list[ChordEvent], key: KeyEstimate) -> list[str]:
    """Detects signature Japanese City Pop harmonic formulas (ii-V-I, Royal Road, Marunouchi)."""
    if len(chords) < 3:
        return []
    rels = [(c.root_pc - key.tonic_pc) % 12 for c in chords]
    # Also test relative major if key is minor (Plastic Love shifts fluidly between F#m & A maj)
    rel_maj_tonic = (key.tonic_pc + 3) % 12 if key.mode == "minor" else key.tonic_pc
    rels_maj = [(c.root_pc - rel_maj_tonic) % 12 for c in chords]

    found: list[str] = []
    for seq in (rels, rels_maj):
        for i in range(len(seq) - 2):
            tri = tuple(seq[i : i + 3])
            if tri in ((2, 7, 0), (5, 7, 0)) and "ii-V-I / IV-V-I (Cadencia Funcional)" not in found:
                found.append("ii-V-I / IV-V-I (Cadencia Funcional)")
        for i in range(len(seq) - 3):
            quad = tuple(seq[i : i + 4])
            if quad == (5, 7, 4, 9) and "Royal Road / Ōdō Shinkō (IV-V-iii-vi)" not in found:
                found.append("Royal Road / Ōdō Shinkō (IV-V-iii-vi)")
            if quad == (5, 4, 9, 0) and "Marunouchi / Just the Two of Us (IV-III7-vi-I)" not in found:
                found.append("Marunouchi / Just the Two of Us (IV-III7-vi-I)")
    return found


def analyze_harmony_and_expectations(
    orig_cqt: CQTFeatures,
    vw_cqt: CQTFeatures,
    orig_beats: BeatGrid,
    vw_beats: BeatGrid,
    segments: list[RawAlignedSegment],
    vocabulary: str = "sevenths",
    cadence_lookahead_sec: float = 2.5,
) -> HarmonicAnalysisResult:
    """
    Performs chord & key analysis on both tracks and quantifies Leonard B. Meyer's (1956)
    harmonic expectation frustration: pre-cadential truncation, unresolved dominants, and stasis.
    """
    key_orig = estimate_key(orig_cqt.chroma_12)
    key_vw = estimate_key(vw_cqt.chroma_12)

    orig_chords = recognize_chords(orig_cqt, orig_beats, key_orig, vocabulary=vocabulary)
    vw_chords = recognize_chords(vw_cqt, vw_beats, key_vw, vocabulary=vocabulary)

    ent_orig = _shannon_entropy_chords(orig_chords)
    ent_vw = _shannon_entropy_chords(vw_chords)

    # Evaluate each aligned Vaporwave segment for pre-cadential truncation
    seg_info: dict[int, tuple[list[str], bool, str | None, str | None]] = {}
    sampled_orig_chord_labels: set[str] = set()
    pre_cadential_loops = 0
    tension_endings = 0
    truncated_cadences = 0
    dominant_total = 0
    dominant_unresolved = 0

    for idx, seg in enumerate(segments):
        span_chords = [
            c
            for c in orig_chords
            if c.end_sec > seg.orig_start_sec + 0.1 and c.start_sec < seg.orig_end_sec - 0.1
        ]
        labels = [c.label for c in span_chords]
        sampled_orig_chord_labels.update(labels)

        # Count dominant chords inside the sampled segment
        for c_i, ch in enumerate(span_chords):
            if ch.function == "D":
                dominant_total += 1
                resolved_in_span = (c_i + 1 < len(span_chords)) and (
                    span_chords[c_i + 1].function == "T"
                )
                if not resolved_in_span:
                    dominant_unresolved += 1

        # Determine if next segment continues linearly or cuts/loops away
        continues_linearly = False
        if idx + 1 < len(segments):
            nxt = segments[idx + 1]
            if abs(nxt.orig_start_sec - seg.orig_end_sec) <= 0.75:
                continues_linearly = True

        truncates = False
        target_chord: str | None = None
        pattern_name: str | None = None

        if span_chords and not continues_linearly:
            last_ch = span_chords[-1]
            if last_ch.function in ("D", "S"):
                tension_endings += 1
                # Look ahead in the ORIGINAL track immediately after seg.orig_end_sec
                future_chords = [
                    c
                    for c in orig_chords
                    if seg.orig_end_sec - 0.15 <= c.start_sec <= seg.orig_end_sec + cadence_lookahead_sec
                ]
                for fc in future_chords:
                    if fc.function == "T" and fc.label != last_ch.label:
                        truncates = True
                        target_chord = f"{fc.label} (Tónica)"
                        pattern_name = f"{last_ch.label} ({last_ch.function}) ↛ {fc.label} (T)"
                        truncated_cadences += 1
                        if seg.loop_cluster_id is not None:
                            pre_cadential_loops += 1
                        break

        seg_info[seg.segment_id] = (labels, truncates, target_chord, pattern_name)

    # Harmonic stasis index combines entropy reduction + concentration on few chords + loop stasis
    entropy_drop = max(0.0, (ent_orig - ent_vw) / max(ent_orig, 0.5))
    unique_orig = len({c.label for c in orig_chords})
    unique_sampled = len(sampled_orig_chord_labels) if sampled_orig_chord_labels else len({c.label for c in vw_chords})
    chord_reduction = max(0.0, 1.0 - (unique_sampled / max(unique_orig, 1)))
    cadence_interruption = truncated_cadences / max(tension_endings, 1) if tension_endings > 0 else 0.0
    dom_unresolved_ratio = dominant_unresolved / max(dominant_total, 1) if dominant_total > 0 else 0.0

    stasis_index = float(
        np.clip(
            0.35 * entropy_drop
            + 0.25 * chord_reduction
            + 0.25 * cadence_interruption
            + 0.15 * dom_unresolved_ratio,
            0.0,
            1.0,
        )
    )

    metrics = HarmonyExpectationMetrics(
        chords_unique_orig=unique_orig,
        chords_unique_vw_sampled=unique_sampled,
        harmonic_entropy_orig=round(ent_orig, 3),
        harmonic_entropy_vw=round(ent_vw, 3),
        harmonic_stasis_index=round(stasis_index, 3),
        pre_cadential_loops_count=pre_cadential_loops,
        cadence_interruption_rate=round(float(cadence_interruption), 3),
        dominant_unresolved_ratio=round(float(dom_unresolved_ratio), 3),
        city_pop_progressions_detected=_detect_city_pop_patterns(orig_chords, key_orig),
    )

    return HarmonicAnalysisResult(
        key_orig=key_orig,
        key_vw=key_vw,
        orig_chords=orig_chords,
        vw_chords=vw_chords,
        segment_cadence_info=seg_info,
        metrics=metrics,
    )
