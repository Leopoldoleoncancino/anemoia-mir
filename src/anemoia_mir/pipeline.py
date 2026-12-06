"""End-to-end AnemoiaMIR analysis orchestrator (Stages 0 through 5)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from anemoia_mir.alignment.cqt_features import extract_cqt_features
from anemoia_mir.alignment.neural_embed import extract_mert_embeddings
from anemoia_mir.alignment.path_sdtw import align_samples_non_monotonic
from anemoia_mir.alignment.pitch_tempo_shift import (
    estimate_continuous_pitch_shift,
    evaluate_varispeed_coupling,
)
from anemoia_mir.config import PairSpec, PipelineConfig, resolve_torch_device
from anemoia_mir.io.audio_loader import load_audio
from anemoia_mir.io.cache import StemCache
from anemoia_mir.reporting.exporters import (
    export_audacity_labels,
    export_chords_midi,
    export_corpus_summary_csv,
    export_json,
    export_markdown_summary,
    export_reaper_regions_csv,
    export_segments_csv,
)
from anemoia_mir.reporting.plots import (
    plot_affective_radar,
    plot_alignment_csm,
    plot_meyer_timeline,
    plot_spectral_degradation,
    plot_ssm_comparison,
)
from anemoia_mir.schemas import (
    AlignedSegment,
    GlobalRemediationMetrics,
    MeyerExpectationMetrics,
    PairAnalysisReport,
    PairMetadata,
    TimbreDegradationMetrics,
)
from anemoia_mir.scoring.meyer_index import compute_affective_profile
from anemoia_mir.separation.demucs_runner import separate_track
from anemoia_mir.syntax.harmony_chords import analyze_harmony_and_expectations
from anemoia_mir.syntax.loops_ssm import analyze_structure_and_loops
from anemoia_mir.syntax.rhythm_beats import (
    compute_onset_sharpness_delta,
    extract_beat_grid,
    format_bar_beat_span,
)
from anemoia_mir.syntax.vocal_formants import analyze_melody_and_voice
from anemoia_mir.timbre.media_artifacts import analyze_media_artifacts
from anemoia_mir.timbre.reverb_rt60 import analyze_reverb_delta
from anemoia_mir.timbre.spectral_loss import analyze_spectral_degradation

logger = logging.getLogger(__name__)


def analyze_pair(
    spec: PairSpec,
    out_dir: Path | str,
    config: PipelineConfig | None = None,
    mode: Literal["mvp", "full"] = "full",
    enable_mert: bool | None = None,
) -> PairAnalysisReport:
    """Runs the complete 6-stage comparative musicological pipeline on an Original/Remediation pair."""
    cfg = (config or PipelineConfig()).apply_mode(mode)
    if enable_mert is not None:
        cfg.alignment.use_mert = enable_mert

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    plots_dir = out_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    device_str = resolve_torch_device(cfg.hardware.device)

    # --- STAGE 0: Ingestion & Normalization ---
    logger.info("[Stage 0] Loading & normalizing audio pair '%s'", spec.pair_id)
    orig_track = load_audio(
        spec.original_path,
        target_sr=cfg.audio.sample_rate,
        target_lufs=cfg.audio.target_lufs,
        normalize_loudness=cfg.audio.normalize_loudness,
    )
    vw_track = load_audio(
        spec.remediation_path,
        target_sr=cfg.audio.sample_rate,
        target_lufs=cfg.audio.target_lufs,
        normalize_loudness=cfg.audio.normalize_loudness,
    )

    # --- STAGE 1: Source Separation (Demucs htdemucs_ft / HPSS fallback) ---
    logger.info("[Stage 1] Separating stems (backend=%s)", cfg.separation.backend)
    cache = StemCache(cfg.cache.stems_dir, enabled=cfg.cache.enabled)
    orig_stems = separate_track(
        orig_track,
        cfg.separation,
        cache=cache,
        device_pref=cfg.hardware.device,
        use_fp16=cfg.hardware.fp16,
        empty_cache=cfg.hardware.empty_cache_between_stages,
    )
    vw_stems = separate_track(
        vw_track,
        cfg.separation,
        cache=cache,
        device_pref=cfg.hardware.device,
        use_fp16=cfg.hardware.fp16,
        empty_cache=cfg.hardware.empty_cache_between_stages,
    )

    # --- STAGE 2: Pitch-, Tempo-, and Loop-Invariant Alignment ---
    logger.info("[Stage 2] Extracting 36-bpo CQT & running Path-SDTW alignment")
    orig_pitched_mono = orig_stems.pitched_mix_mono()
    vw_pitched_mono = vw_stems.pitched_mix_mono()

    orig_cqt = extract_cqt_features(
        orig_pitched_mono,
        sr=orig_track.sr,
        hop_length=cfg.alignment.cqt_hop_length,
        bins_per_octave=cfg.alignment.cqt_bins_per_octave,
        n_octaves=cfg.alignment.cqt_n_octaves,
    )
    vw_cqt = extract_cqt_features(
        vw_pitched_mono,
        sr=vw_track.sr,
        hop_length=cfg.alignment.cqt_hop_length,
        bins_per_octave=cfg.alignment.cqt_bins_per_octave,
        n_octaves=cfg.alignment.cqt_n_octaves,
    )

    pitch_est = estimate_continuous_pitch_shift(
        orig_cqt, vw_cqt, max_semitones=cfg.alignment.max_pitch_shift_semitones
    )

    mert_orig = None
    mert_vw = None
    if cfg.alignment.use_mert:
        mert_orig = extract_mert_embeddings(
            orig_track.mono,
            orig_track.sr,
            target_n_frames=orig_cqt.chroma_36.shape[1],
            model_id=cfg.alignment.mert_model_id,
            device_pref=cfg.hardware.device,
            use_fp16=cfg.hardware.fp16,
            empty_cache=cfg.hardware.empty_cache_between_stages,
        )
        mert_vw = extract_mert_embeddings(
            vw_track.mono,
            vw_track.sr,
            target_n_frames=vw_cqt.chroma_36.shape[1],
            model_id=cfg.alignment.mert_model_id,
            device_pref=cfg.hardware.device,
            use_fp16=cfg.hardware.fp16,
            empty_cache=cfg.hardware.empty_cache_between_stages,
        )

    alignment = align_samples_non_monotonic(
        orig_cqt,
        vw_cqt,
        pitch_est,
        cfg.alignment,
        mert_orig=mert_orig,
        mert_vw=mert_vw,
    )

    # --- STAGE 3: Syntactic & Meyer Expectation Metrics ---
    logger.info("[Stage 3] Computing beats, chords, SSM stasis, and vocal formants")
    orig_beats = extract_beat_grid(
        orig_track.mono,
        orig_track.sr,
        backend=cfg.syntax.beat_backend,
        start_bpm=105.0,
        device_pref=cfg.hardware.device,
        empty_cache=cfg.hardware.empty_cache_between_stages,
    )
    vw_beats = extract_beat_grid(
        vw_track.mono,
        vw_track.sr,
        backend=cfg.syntax.beat_backend,
        start_bpm=max(55.0, orig_beats.bpm * alignment.global_tempo_ratio),
        device_pref=cfg.hardware.device,
        empty_cache=cfg.hardware.empty_cache_between_stages,
    )

    # True effective remediation BPM derived from aligned diagonal slope (immune to octave-BPM errors)
    tempo_ratio = alignment.global_tempo_ratio
    effective_vw_bpm = round(orig_beats.bpm * tempo_ratio, 2)
    slowdown_pct = round((tempo_ratio - 1.0) * 100.0, 2)
    varispeed_ok, varispeed_err = evaluate_varispeed_coupling(tempo_ratio, pitch_est.pitch_shift_cents)

    onset_orig, onset_vw, onset_delta_pct = compute_onset_sharpness_delta(
        orig_stems.drums_mono(), vw_stems.drums_mono(), orig_track.sr, alignment.segments
    )

    harm_res = analyze_harmony_and_expectations(
        orig_cqt,
        vw_cqt,
        orig_beats,
        vw_beats,
        alignment.segments,
        vocabulary=cfg.syntax.chord_vocabulary,
        cadence_lookahead_sec=cfg.syntax.cadence_lookahead_sec,
    )

    ssm_res = analyze_structure_and_loops(
        orig_cqt,
        vw_cqt,
        alignment,
        vw_duration_sec=vw_track.duration_sec,
        onset_orig=onset_orig,
        onset_vw=onset_vw,
        onset_delta_pct=onset_delta_pct,
        micro_glitch_max_sec=cfg.alignment.micro_glitch_max_sec,
    )

    vocal_metrics, _c_orig, c_vw = analyze_melody_and_voice(
        orig_stems.vocals_mono(),
        vw_stems.vocals_mono(),
        orig_track.sr,
        alignment.segments,
        f0_backend=cfg.syntax.vocal_f0_backend,
        formant_backend=cfg.syntax.formant_backend,
        device_pref=cfg.hardware.device,
        empty_cache=cfg.hardware.empty_cache_between_stages,
        global_pitch_hint_st=pitch_est.pitch_shift_semitones,
    )

    # --- STAGE 4: Timbral & Media Degradation (Bolter & Grusin) ---
    logger.info("[Stage 4] Quantifying paired spectral loss, reverb ΔRT60/ΔDRR, and media artifacts")
    spec_res = analyze_spectral_degradation(
        orig_track.mono,
        vw_track.mono,
        orig_track.sr,
        alignment.segments,
        n_fft=cfg.timbre.n_fft,
        hop_length=cfg.timbre.hop_length,
        high_freq_cutoff_hz=cfg.timbre.high_freq_cutoff_hz,
    )

    rt60_o, rt60_v, rt60_d, drr_o, drr_v, drr_d = analyze_reverb_delta(
        orig_track.mono, vw_track.mono, orig_track.sr, alignment.segments
    )

    artifacts = analyze_media_artifacts(
        orig_track.stereo,
        vw_track.stereo,
        orig_track.mono,
        vw_track.mono,
        orig_track.sr,
        alignment.segments,
        vw_vocal_contour=c_vw,
        wow_flutter_band_hz=cfg.timbre.wow_flutter_band_hz,
    )

    timbre_metrics = TimbreDegradationMetrics(
        spectral_centroid_orig_hz=spec_res.spectral_centroid_orig_hz,
        spectral_centroid_vw_hz=spec_res.spectral_centroid_vw_hz,
        spectral_centroid_delta_pct=spec_res.spectral_centroid_delta_pct,
        rolloff_85_orig_hz=spec_res.rolloff_85_orig_hz,
        rolloff_85_vw_hz=spec_res.rolloff_85_vw_hz,
        rolloff_85_delta_hz=spec_res.rolloff_85_delta_hz,
        rolloff_95_orig_hz=spec_res.rolloff_95_orig_hz,
        rolloff_95_vw_hz=spec_res.rolloff_95_vw_hz,
        rolloff_95_delta_hz=spec_res.rolloff_95_delta_hz,
        high_freq_energy_loss_db_gt4k=spec_res.high_freq_energy_loss_db_gt4k,
        spectral_tilt_orig_db_oct=spec_res.spectral_tilt_orig_db_oct,
        spectral_tilt_vw_db_oct=spec_res.spectral_tilt_vw_db_oct,
        spectral_tilt_delta_db_oct=spec_res.spectral_tilt_delta_db_oct,
        rt60_orig_sec=rt60_o,
        rt60_vw_sec=rt60_v,
        rt60_delta_sec=rt60_d,
        drr_orig_db=drr_o,
        drr_vw_db=drr_v,
        drr_delta_db=drr_d,
        **artifacts,
    )

    # Assemble Pydantic AlignedSegments with bar.beat spans & cadence annotations
    aligned_models: list[AlignedSegment] = []
    for raw in alignment.segments:
        ch_span, trunc, target_ch, pat = harm_res.segment_cadence_info.get(
            raw.segment_id, ([], False, None, None)
        )
        aligned_models.append(
            AlignedSegment(
                segment_id=raw.segment_id,
                vw_start_sec=raw.vw_start_sec,
                vw_end_sec=raw.vw_end_sec,
                vw_duration_sec=round(raw.vw_end_sec - raw.vw_start_sec, 3),
                orig_start_sec=raw.orig_start_sec,
                orig_end_sec=raw.orig_end_sec,
                orig_duration_sec=round(raw.orig_end_sec - raw.orig_start_sec, 3),
                orig_bars=format_bar_beat_span(raw.orig_start_sec, raw.orig_end_sec, orig_beats),
                local_tempo_ratio=raw.local_tempo_ratio,
                local_pitch_semitones=raw.local_pitch_semitones,
                confidence_csm=raw.confidence_csm,
                is_loop_repetition=raw.is_loop_repetition,
                loop_cluster_id=raw.loop_cluster_id,
                transition_type=raw.transition_type,  # type: ignore[arg-type]
                orig_chords_span=ch_span,
                truncates_cadence=trunc,
                truncated_target_chord=target_ch,
                cadence_pattern_detected=pat,
            )
        )

    global_metrics = GlobalRemediationMetrics(
        tempo_original_bpm=orig_beats.bpm,
        tempo_remediation_bpm=effective_vw_bpm,
        tempo_ratio=tempo_ratio,
        slowdown_percent=slowdown_pct,
        pitch_shift_semitones=pitch_est.pitch_shift_semitones,
        pitch_shift_cents=pitch_est.pitch_shift_cents,
        tuning_deviation_cents=pitch_est.tuning_deviation_cents,
        varispeed_coupled=varispeed_ok,
        varispeed_coupling_error_cents=varispeed_err,
        key_original=harm_res.key_orig.label,
        key_remediation=harm_res.key_vw.label,
        source_coverage_ratio=alignment.source_coverage_ratio,
        remediation_coverage_ratio=alignment.remediation_coverage_ratio,
    )

    meyer_metrics = MeyerExpectationMetrics(
        harmony=harm_res.metrics,
        structure_and_rhythm=ssm_res.metrics,
        melody_and_voice=vocal_metrics,
    )

    affective_profile = compute_affective_profile(global_metrics, meyer_metrics, timbre_metrics)

    report = PairAnalysisReport(
        metadata=PairMetadata(
            pair_id=spec.pair_id,
            corpus_work=spec.corpus_work,
            original_artist=spec.original_artist,
            original_year=spec.original_year,
            remediation_artist=spec.remediation_artist,
            remediation_year=spec.remediation_year,
            subgenre_tag=spec.subgenre_tag,
            original_file=str(spec.original_path),
            remediation_file=str(spec.remediation_path),
            original_duration_sec=round(orig_track.duration_sec, 2),
            remediation_duration_sec=round(vw_track.duration_sec, 2),
            sample_rate=orig_track.sr,
            original_lufs=orig_track.original_lufs,
            remediation_lufs=vw_track.original_lufs,
            separation_backend_used=orig_stems.backend_used,
            alignment_backend_used=alignment.backend_used,
            hardware_device=device_str,
        ),
        global_remediation=global_metrics,
        alignment_segments=aligned_models,
        meyer_expectation=meyer_metrics,
        timbre_degradation=timbre_metrics,
        affective_profile=affective_profile,
    )

    # --- STAGE 5: Reporting, Plots & DAW/Score Exports ---
    logger.info("[Stage 5] Exporting JSON, CSV, DAW labels, MIDI, and 300 DPI plots to %s", out_path)
    formats = set(cfg.reporting.export_formats)
    if "json" in formats:
        export_json(report, out_path)
        export_markdown_summary(report, out_path)
    if "csv" in formats:
        export_segments_csv(report, out_path)
        export_corpus_summary_csv([report], out_path / "pair_summary.csv")
    if "audacity" in formats:
        export_audacity_labels(report, out_path)
    if "reaper" in formats:
        export_reaper_regions_csv(report, out_path)
    if "midi" in formats:
        export_chords_midi(
            harm_res.orig_chords,
            harm_res.vw_chords,
            orig_beats.bpm,
            effective_vw_bpm,
            out_path,
        )
    if "plots" in formats:
        dpi = cfg.reporting.dpi
        plot_alignment_csm(alignment, report, plots_dir / "01_alignment_csm_path.png", dpi=dpi)
        plot_ssm_comparison(ssm_res, report, plots_dir / "02_ssm_comparison.png", dpi=dpi)
        plot_spectral_degradation(spec_res, report, plots_dir / "03_spectral_degradation.png", dpi=dpi)
        plot_meyer_timeline(report, plots_dir / "04_meyer_timeline.png", dpi=dpi)
        plot_affective_radar([report], plots_dir / "05_affective_radar.png", dpi=dpi)

    return report
