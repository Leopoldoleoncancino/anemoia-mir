"""Computes the 5-axis Affective Profile and Meyer Expectation Frustration Index (IEM)."""

from __future__ import annotations

import numpy as np

from anemoia_mir.schemas import (
    AffectiveAxes,
    AffectiveProfile,
    GlobalRemediationMetrics,
    MeyerExpectationMetrics,
    TimbreDegradationMetrics,
)


def compute_affective_profile(
    glob: GlobalRemediationMetrics,
    meyer: MeyerExpectationMetrics,
    timbre: TimbreDegradationMetrics,
) -> AffectiveProfile:
    """
    Aggregates quantitative DSP/MIR measurements onto 5 normalized (0–100) axes anchored
    in Meyer (1956), Bolter & Grusin (2011), Fisher (2014), and Cantinelli (2021).
    """
    # 1. Motor Inhibition (slowdown + loss of percussive onset sharpness)
    slowdown_score = float(np.clip(-glob.slowdown_percent / 30.0, 0.0, 1.0))
    onset_loss_score = float(np.clip(-meyer.structure_and_rhythm.onset_sharpness_delta_pct / 50.0, 0.0, 1.0))
    motor_inhibition = 100.0 * (0.65 * slowdown_score + 0.35 * onset_loss_score)

    # 2. Harmonic Stasis (Meyer pre-cadential truncation + harmonic entropy drop + loop recurrence)
    h = meyer.harmony
    s = meyer.structure_and_rhythm
    harmonic_stasis = 100.0 * float(
        np.clip(
            0.45 * h.harmonic_stasis_index
            + 0.30 * h.cadence_interruption_rate
            + 0.25 * s.loop_recurrence_ratio,
            0.0,
            1.0,
        )
    )

    # 3. Fragmentation & Glitch (abrupt cuts, micro-glitches, intra-phrase cuts, teleology dissolution)
    cut_score = float(np.clip(s.abrupt_cuts_per_minute / 8.0, 0.0, 1.0))
    glitch_score = float(np.clip(s.micro_glitches_count / 6.0, 0.0, 1.0))
    fragmentation_glitch = 100.0 * float(
        np.clip(
            0.35 * s.teleology_dissolution_score
            + 0.25 * cut_score
            + 0.20 * meyer.melody_and_voice.melodic_fragmentation_index
            + 0.20 * glitch_score,
            0.0,
            1.0,
        )
    )

    # 4. Vocal Depersonalization (F0 lowering + F1/F2 formant shift + varispeed coupling)
    varispeed_bonus = 0.12 if (glob.varispeed_coupled and glob.slowdown_percent <= -8.0) else 0.0
    vocal_depersonalization = 100.0 * float(
        np.clip(meyer.melody_and_voice.vocal_depersonalization_index + varispeed_bonus, 0.0, 1.0)
    )

    # 5. Media Opacity / Hypermediacy (Bolter & Grusin: low-pass + added reverb + tape artifacts)
    lp_score = float(np.clip(-timbre.spectral_centroid_delta_pct / 45.0, 0.0, 1.0))
    hf_score = float(np.clip(-timbre.high_freq_energy_loss_db_gt4k / 16.0, 0.0, 1.0))
    rev_score = float(np.clip(timbre.rt60_delta_sec / 1.8, 0.0, 1.0))
    drr_score = float(np.clip(-timbre.drr_delta_db / 7.0, 0.0, 1.0))
    wf_score = float(np.clip(timbre.wow_flutter_cents_rms / 15.0, 0.0, 1.0))
    media_opacity = 100.0 * float(
        np.clip(
            0.30 * lp_score + 0.20 * hf_score + 0.25 * rev_score + 0.15 * drr_score + 0.10 * wf_score,
            0.0,
            1.0,
        )
    )

    iem = (
        0.24 * motor_inhibition
        + 0.26 * harmonic_stasis
        + 0.16 * fragmentation_glitch
        + 0.16 * vocal_depersonalization
        + 0.18 * media_opacity
    )

    if iem >= 60.0 and glob.slowdown_percent <= -8.0:
        if timbre.rt60_delta_sec >= 0.8 and media_opacity >= 60.0:
            regime = "Anemoia Espacial / Mallsoft (Alta Inhibición + Opacidad Acústica)"
        else:
            regime = "Anemoia / Alta Inhibición Teleológica (Vaporwave Clásico)"
    elif iem >= 38.0 and glob.slowdown_percent <= 2.0:
        regime = "Transición Hauntológica / Remediación Moderada"
    elif glob.slowdown_percent > 3.0:
        regime = "Euforia Remediada / Celebración Retro (Future Funk / Edit Acelerado)"
    else:
        regime = "Remediación Ligera / Continuidad Teleológica Preservada"

    notes: list[str] = []
    if glob.slowdown_percent <= -10.0:
        notes.append(
            f"Ralentización marcada ({glob.slowdown_percent:+.1f}%, {glob.pitch_shift_semitones:+.2f} st) "
            + ("con acoplamiento varispeed de cinta/vinilo." if glob.varispeed_coupled else "con time-stretching desacoplado.")
        )
    elif glob.slowdown_percent >= 5.0:
        notes.append(
            f"Aceleración motriz ({glob.slowdown_percent:+.1f}%, {glob.pitch_shift_semitones:+.2f} st), "
            "compatible con régimen de celebración retro (Future Funk) más que inhibición anemoica."
        )
    if h.pre_cadential_loops_count > 0:
        notes.append(
            f"Se detectaron {h.pre_cadential_loops_count} bucles con truncamiento pre-cadencial "
            f"(tasa de interrupción cadencial: {h.cadence_interruption_rate * 100:.0f}%)."
        )
    if timbre.spectral_centroid_delta_pct <= -15.0 or timbre.rt60_delta_sec >= 0.4:
        notes.append(
            f"Opacidad mediática: pérdida de centroide espectral de {timbre.spectral_centroid_delta_pct:+.1f}% "
            f"y reverberación añadida ΔRT60 = {timbre.rt60_delta_sec:+.2f} s."
        )
    if meyer.melody_and_voice.formant_f1_shift_pct <= -10.0:
        notes.append(
            f"Despersonalización vocal: descenso conjunto de F0 ({meyer.melody_and_voice.vocal_f0_shift_semitones:+.2f} st) "
            f"y formante F1 ({meyer.melody_and_voice.formant_f1_shift_pct:+.1f}%)."
        )

    return AffectiveProfile(
        axes_0_to_100=AffectiveAxes(
            motor_inhibition=round(motor_inhibition, 1),
            harmonic_stasis=round(harmonic_stasis, 1),
            fragmentation_glitch=round(fragmentation_glitch, 1),
            vocal_depersonalization=round(vocal_depersonalization, 1),
            media_opacity=round(media_opacity, 1),
        ),
        meyer_frustration_index=round(iem, 1),
        regime_classification=regime,
        interpretation_notes=notes,
    )
