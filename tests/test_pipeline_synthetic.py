"""End-to-end deterministic verification suite using synthetic City Pop -> Vaporwave & Future Funk."""

from __future__ import annotations

from pathlib import Path

import pytest

from anemoia_mir.config import PairSpec, PipelineConfig
from anemoia_mir.pipeline import analyze_pair
from anemoia_mir.synthetic import generate_plastic_love_synthetic_benchmark


@pytest.fixture(scope="module")
def synth_benchmark(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("anemoia_synth")
    return generate_plastic_love_synthetic_benchmark(base / "audio")


def test_vaporwave_varispeed_loops_timbre_and_exports(
    synth_benchmark: dict[str, Path], tmp_path: Path
) -> None:
    cfg = PipelineConfig()
    cfg.cache.enabled = False
    spec = PairSpec(
        pair_id="test_plastic_love_vw",
        corpus_work="Plastic Love Synth",
        original_artist="City Pop Synth",
        remediation_artist="Vaporwave 0.80x",
        subgenre_tag="classic_vaporwave",
        original_path=synth_benchmark["original"],
        remediation_path=synth_benchmark["vaporwave"],
    )

    out_dir = tmp_path / "out_vw"
    rep = analyze_pair(spec, out_dir=out_dir, config=cfg, mode="mvp")

    # 1. Exact varispeed tempo (0.80x -> -20%) and continuous pitch shift (-3.86 st)
    assert 0.74 <= rep.global_remediation.tempo_ratio <= 0.86
    assert -26.0 <= rep.global_remediation.slowdown_percent <= -14.0
    assert abs(rep.global_remediation.pitch_shift_semitones - (-3.86)) <= 0.35
    assert rep.global_remediation.varispeed_coupled is True

    # 2. Non-monotonic sample alignment & loop recurrence
    assert len(rep.alignment_segments) >= 4
    assert rep.meyer_expectation.structure_and_rhythm.loop_recurrence_ratio >= 0.45
    assert rep.meyer_expectation.structure_and_rhythm.max_consecutive_loop_repeats >= 3

    # 3. Media degradation: low-pass brightness loss & added reverberation
    assert rep.timbre_degradation.spectral_centroid_delta_pct <= -20.0
    assert rep.timbre_degradation.high_freq_energy_loss_db_gt4k <= -6.0
    assert rep.timbre_degradation.rt60_delta_sec >= 0.25

    # 4. Vocal F0 downward shift
    assert rep.meyer_expectation.melody_and_voice.vocal_f0_shift_semitones <= -2.5

    # 5. All academic & DAW artifacts exist
    assert (out_dir / "report.json").exists()
    assert (out_dir / "segments_aligned.csv").exists()
    assert (out_dir / "daw_labels" / "labels_audacity_vaporwave.txt").exists()
    assert (out_dir / "daw_labels" / "regions_reaper_vaporwave.csv").exists()
    assert (out_dir / "scores" / "chords_original.mid").exists()
    for plot_name in (
        "01_alignment_csm_path.png",
        "02_ssm_comparison.png",
        "03_spectral_degradation.png",
        "04_meyer_timeline.png",
        "05_affective_radar.png",
    ):
        assert (out_dir / "plots" / plot_name).exists()


def test_vaporwave_vs_future_funk_separation(
    synth_benchmark: dict[str, Path], tmp_path: Path
) -> None:
    cfg = PipelineConfig()
    cfg.cache.enabled = False

    rep_vw = analyze_pair(
        PairSpec(
            pair_id="cmp_vw",
            original_path=synth_benchmark["original"],
            remediation_path=synth_benchmark["vaporwave"],
            subgenre_tag="classic_vaporwave",
        ),
        out_dir=tmp_path / "vw",
        config=cfg,
        mode="mvp",
    )
    rep_ff = analyze_pair(
        PairSpec(
            pair_id="cmp_ff",
            original_path=synth_benchmark["original"],
            remediation_path=synth_benchmark["future_funk"],
            subgenre_tag="future_funk",
        ),
        out_dir=tmp_path / "ff",
        config=cfg,
        mode="mvp",
    )

    # Future Funk must show positive tempo speedup and positive pitch shift
    assert rep_ff.global_remediation.tempo_ratio >= 1.10
    assert rep_ff.global_remediation.pitch_shift_semitones >= 1.8

    # Vaporwave must score significantly higher on Meyer Frustration Index, Motor Inhibition, and Media Opacity
    assert rep_vw.affective_profile.meyer_frustration_index > rep_ff.affective_profile.meyer_frustration_index + 20.0
    assert rep_vw.affective_profile.axes_0_to_100.motor_inhibition > rep_ff.affective_profile.axes_0_to_100.motor_inhibition + 40.0
    assert rep_vw.affective_profile.axes_0_to_100.media_opacity > rep_ff.affective_profile.axes_0_to_100.media_opacity + 30.0
