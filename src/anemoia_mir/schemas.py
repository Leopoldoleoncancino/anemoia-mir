"""Strict Pydantic v2 output schemas for academic reproducibility."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PairMetadata(BaseModel):
    pair_id: str
    corpus_work: str = "Unknown"
    original_artist: str = "Unknown"
    original_year: int | None = None
    remediation_artist: str = "Unknown"
    remediation_year: int | None = None
    subgenre_tag: str = "vaporwave"
    original_file: str
    remediation_file: str
    original_duration_sec: float
    remediation_duration_sec: float
    sample_rate: int = 44100
    original_lufs: float
    remediation_lufs: float
    separation_backend_used: str
    alignment_backend_used: str
    hardware_device: str


class GlobalRemediationMetrics(BaseModel):
    tempo_original_bpm: float
    tempo_remediation_bpm: float
    tempo_ratio: float = Field(description="Local/global playback speed factor alpha (<1 slowdown, >1 speedup).")
    slowdown_percent: float = Field(description="(alpha - 1.0) * 100. Negative = slower than original.")
    pitch_shift_semitones: float
    pitch_shift_cents: float
    tuning_deviation_cents: float = Field(description="Residual microtonal deviation from nearest equal-tempered semitone.")
    varispeed_coupled: bool = Field(description="True if pitch shift matches 12*log2(tempo_ratio) within 25 cents.")
    varispeed_coupling_error_cents: float
    key_original: str
    key_remediation: str
    source_coverage_ratio: float = Field(ge=0.0, le=1.0, description="Fraction of original duration actually used in remediation.")
    remediation_coverage_ratio: float = Field(ge=0.0, le=1.0, description="Fraction of remediation matched to the original.")


class AlignedSegment(BaseModel):
    segment_id: int
    vw_start_sec: float
    vw_end_sec: float
    vw_duration_sec: float
    orig_start_sec: float
    orig_end_sec: float
    orig_duration_sec: float
    orig_bars: str = Field(description="Estimated bar.beat span in original track, e.g. '25.1-28.4'.")
    local_tempo_ratio: float
    local_pitch_semitones: float
    confidence_csm: float = Field(ge=0.0, le=1.0)
    is_loop_repetition: bool = False
    loop_cluster_id: str | None = None
    transition_type: Literal[
        "normal_entry",
        "continuous",
        "abrupt_loop_back",
        "abrupt_jump_forward",
        "abrupt_jump_back",
        "micro_glitch",
    ] = "normal_entry"
    orig_chords_span: list[str] = Field(default_factory=list)
    truncates_cadence: bool = False
    truncated_target_chord: str | None = None
    cadence_pattern_detected: str | None = None


class HarmonyExpectationMetrics(BaseModel):
    chords_unique_orig: int
    chords_unique_vw_sampled: int
    harmonic_entropy_orig: float = Field(description="Shannon entropy (bits) of chord distribution in original.")
    harmonic_entropy_vw: float = Field(description="Shannon entropy (bits) of chord distribution in remediation.")
    harmonic_stasis_index: float = Field(ge=0.0, le=1.0)
    pre_cadential_loops_count: int
    cadence_interruption_rate: float = Field(ge=0.0, le=1.0)
    dominant_unresolved_ratio: float = Field(ge=0.0, le=1.0)
    city_pop_progressions_detected: list[str] = Field(default_factory=list)


class StructureRhythmMetrics(BaseModel):
    loop_recurrence_ratio: float = Field(ge=0.0, le=1.0)
    max_consecutive_loop_repeats: int
    mean_segment_duration_sec: float
    abrupt_cuts_per_minute: float
    micro_glitches_count: int
    micro_glitch_max_sec: float
    onset_sharpness_orig: float
    onset_sharpness_vw: float
    onset_sharpness_delta_pct: float
    ssm_novelty_ratio: float = Field(description="Ratio of structural novelty (VW / Original); lower implies stasis.")
    teleology_dissolution_score: float = Field(ge=0.0, le=1.0)


class MelodyVoiceMetrics(BaseModel):
    vocal_f0_orig_median_hz: float
    vocal_f0_vw_median_hz: float
    vocal_f0_shift_semitones: float
    formant_f1_orig_hz: float
    formant_f1_vw_hz: float
    formant_f1_shift_pct: float
    formant_f2_orig_hz: float
    formant_f2_vw_hz: float
    formant_f2_shift_pct: float
    vocal_depersonalization_index: float = Field(ge=0.0, le=1.0)
    intra_phrase_cuts_count: int
    melodic_fragmentation_index: float = Field(ge=0.0, le=1.0)


class MeyerExpectationMetrics(BaseModel):
    harmony: HarmonyExpectationMetrics
    structure_and_rhythm: StructureRhythmMetrics
    melody_and_voice: MelodyVoiceMetrics


class TimbreDegradationMetrics(BaseModel):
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
    rt60_orig_sec: float
    rt60_vw_sec: float
    rt60_delta_sec: float
    drr_orig_db: float
    drr_vw_db: float
    drr_delta_db: float
    noise_floor_delta_db: float
    stereo_width_orig: float
    stereo_width_vw: float
    stereo_width_delta: float
    crest_factor_orig_db: float
    crest_factor_vw_db: float
    crest_factor_delta_db: float
    wow_flutter_cents_rms: float


class AffectiveAxes(BaseModel):
    motor_inhibition: float = Field(ge=0.0, le=100.0)
    harmonic_stasis: float = Field(ge=0.0, le=100.0)
    fragmentation_glitch: float = Field(ge=0.0, le=100.0)
    vocal_depersonalization: float = Field(ge=0.0, le=100.0)
    media_opacity: float = Field(ge=0.0, le=100.0)


class AffectiveProfile(BaseModel):
    axes_0_to_100: AffectiveAxes
    meyer_frustration_index: float = Field(ge=0.0, le=100.0)
    regime_classification: str
    interpretation_notes: list[str] = Field(default_factory=list)


class PairAnalysisReport(BaseModel):
    schema_version: str = "1.0.0"
    metadata: PairMetadata
    global_remediation: GlobalRemediationMetrics
    alignment_segments: list[AlignedSegment]
    meyer_expectation: MeyerExpectationMetrics
    timbre_degradation: TimbreDegradationMetrics
    affective_profile: AffectiveProfile
