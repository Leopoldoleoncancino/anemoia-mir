"""Exporters for JSON, academic CSVs, Audacity/Reaper label tracks, and MuseScore MIDI."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pretty_midi

from anemoia_mir.schemas import PairAnalysisReport
from anemoia_mir.syntax.harmony_chords import ChordEvent

_QUALITY_INTERVALS: dict[str, list[int]] = {
    "maj": [0, 4, 7],
    "m": [0, 3, 7],
    "maj7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10],
    "7": [0, 4, 7, 10],
    "m7b5": [0, 3, 6, 10],
}


def export_json(report: PairAnalysisReport, out_dir: Path) -> Path:
    out_path = out_dir / "report.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def export_segments_csv(report: PairAnalysisReport, out_dir: Path) -> Path:
    out_path = out_dir / "segments_aligned.csv"
    rows = [seg.model_dump() for seg in report.alignment_segments]
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def flatten_report_for_corpus_csv(report: PairAnalysisReport) -> dict[str, object]:
    """Produces a flat 1-row dictionary ready for SPSS, R, or Pandas corpus tables."""
    m = report.metadata
    g = report.global_remediation
    h = report.meyer_expectation.harmony
    s = report.meyer_expectation.structure_and_rhythm
    v = report.meyer_expectation.melody_and_voice
    t = report.timbre_degradation
    a = report.affective_profile
    return {
        "pair_id": m.pair_id,
        "corpus_work": m.corpus_work,
        "original_artist": m.original_artist,
        "remediation_artist": m.remediation_artist,
        "subgenre_tag": m.subgenre_tag,
        "tempo_orig_bpm": g.tempo_original_bpm,
        "tempo_vw_bpm": g.tempo_remediation_bpm,
        "tempo_ratio": g.tempo_ratio,
        "slowdown_pct": g.slowdown_percent,
        "pitch_shift_st": g.pitch_shift_semitones,
        "pitch_shift_cents": g.pitch_shift_cents,
        "varispeed_coupled": g.varispeed_coupled,
        "key_orig": g.key_original,
        "key_vw": g.key_remediation,
        "source_coverage": g.source_coverage_ratio,
        "remed_coverage": g.remediation_coverage_ratio,
        "segments_count": len(report.alignment_segments),
        "harmonic_entropy_orig": h.harmonic_entropy_orig,
        "harmonic_entropy_vw": h.harmonic_entropy_vw,
        "harmonic_stasis_index": h.harmonic_stasis_index,
        "pre_cadential_loops": h.pre_cadential_loops_count,
        "cadence_interruption_rate": h.cadence_interruption_rate,
        "loop_recurrence_ratio": s.loop_recurrence_ratio,
        "max_consec_loops": s.max_consecutive_loop_repeats,
        "abrupt_cuts_per_min": s.abrupt_cuts_per_minute,
        "micro_glitches": s.micro_glitches_count,
        "onset_sharpness_delta_pct": s.onset_sharpness_delta_pct,
        "teleology_dissolution": s.teleology_dissolution_score,
        "vocal_f0_shift_st": v.vocal_f0_shift_semitones,
        "formant_f1_shift_pct": v.formant_f1_shift_pct,
        "formant_f2_shift_pct": v.formant_f2_shift_pct,
        "vocal_depersonalization": v.vocal_depersonalization_index,
        "spectral_centroid_delta_pct": t.spectral_centroid_delta_pct,
        "rolloff_85_delta_hz": t.rolloff_85_delta_hz,
        "hf_loss_db_gt4k": t.high_freq_energy_loss_db_gt4k,
        "rt60_delta_sec": t.rt60_delta_sec,
        "drr_delta_db": t.drr_delta_db,
        "wow_flutter_cents_rms": t.wow_flutter_cents_rms,
        "axis_motor_inhibition": a.axes_0_to_100.motor_inhibition,
        "axis_harmonic_stasis": a.axes_0_to_100.harmonic_stasis,
        "axis_fragmentation_glitch": a.axes_0_to_100.fragmentation_glitch,
        "axis_vocal_depersonalization": a.axes_0_to_100.vocal_depersonalization,
        "axis_media_opacity": a.axes_0_to_100.media_opacity,
        "meyer_frustration_index": a.meyer_frustration_index,
        "regime_classification": a.regime_classification,
    }


def export_corpus_summary_csv(reports: list[PairAnalysisReport], out_path: Path) -> Path:
    df = pd.DataFrame([flatten_report_for_corpus_csv(r) for r in reports])
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def export_audacity_labels(report: PairAnalysisReport, out_dir: Path) -> tuple[Path, Path]:
    """
    Exports tab-separated label tracks directly importable via
    Audacity -> File -> Import -> Labels...
    """
    daw_dir = out_dir / "daw_labels"
    daw_dir.mkdir(parents=True, exist_ok=True)
    vw_path = daw_dir / "labels_audacity_vaporwave.txt"
    orig_path = daw_dir / "labels_audacity_original.txt"

    vw_lines: list[str] = []
    orig_lines: list[str] = []
    for seg in report.alignment_segments:
        tag = seg.loop_cluster_id or f"S{seg.segment_id}"
        cad = f" [CADENCIA TRUNCADA -> {seg.truncated_target_chord}]" if seg.truncates_cadence else ""
        chords_str = " ".join(seg.orig_chords_span[:4])
        vw_lbl = f"{tag} | orig c.{seg.orig_bars} ({seg.orig_start_sec:.1f}-{seg.orig_end_sec:.1f}s) | {chords_str}{cad}"
        orig_lbl = f"Sampled by {tag} (seg #{seg.segment_id} @ {seg.vw_start_sec:.1f}s){cad}"
        vw_lines.append(f"{seg.vw_start_sec:.3f}\t{seg.vw_end_sec:.3f}\t{vw_lbl}")
        orig_lines.append(f"{seg.orig_start_sec:.3f}\t{seg.orig_end_sec:.3f}\t{orig_lbl}")

    vw_path.write_text("\n".join(vw_lines) + "\n", encoding="utf-8")
    orig_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
    return vw_path, orig_path


def export_reaper_regions_csv(report: PairAnalysisReport, out_dir: Path) -> Path:
    """Exports native Reaper Region/Marker Manager CSV (View -> Region/Marker Manager -> Import)."""
    daw_dir = out_dir / "daw_labels"
    daw_dir.mkdir(parents=True, exist_ok=True)
    out_path = daw_dir / "regions_reaper_vaporwave.csv"

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["#", "Name", "Start", "End", "Length", "Color"])
        for seg in report.alignment_segments:
            tag = seg.loop_cluster_id or f"S{seg.segment_id}"
            cad = " [CAD-CUT]" if seg.truncates_cadence else ""
            name = f"{tag} c.{seg.orig_bars} ({seg.transition_type}){cad}"
            dur = seg.vw_end_sec - seg.vw_start_sec
            color = "E53935" if seg.truncates_cadence else ("5C6BC0" if seg.loop_cluster_id else "607D8B")
            writer.writerow(
                [f"R{seg.segment_id}", name, f"{seg.vw_start_sec:.3f}", f"{seg.vw_end_sec:.3f}", f"{dur:.3f}", color]
            )
    return out_path


def export_chords_midi(
    orig_chords: list[ChordEvent],
    vw_chords: list[ChordEvent],
    bpm_orig: float,
    bpm_vw: float,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Exports harmonic chord reductions as standard MIDI files ready to open in MuseScore."""
    scores_dir = out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)

    def _write(chords: list[ChordEvent], bpm: float, path: Path) -> Path:
        pm = pretty_midi.PrettyMIDI(initial_tempo=max(40.0, min(220.0, bpm)))
        inst = pretty_midi.Instrument(program=4, name="Electric Piano Chords")  # City Pop Rhodes EP!
        for ch in chords:
            if ch.end_sec <= ch.start_sec + 0.05:
                continue
            intervals = _QUALITY_INTERVALS.get(ch.quality, [0, 4, 7])
            base_midi = 48 + ch.root_pc  # C3 octave
            for iv in intervals:
                note = pretty_midi.Note(
                    velocity=80,
                    pitch=int(base_midi + iv),
                    start=float(ch.start_sec),
                    end=float(ch.end_sec),
                )
                inst.notes.append(note)
        pm.instruments.append(inst)
        pm.write(str(path))
        return path

    p_orig = _write(orig_chords, bpm_orig, scores_dir / "chords_original.mid")
    p_vw = _write(vw_chords, bpm_vw, scores_dir / "chords_remediation.mid")
    return p_orig, p_vw


def export_markdown_summary(report: PairAnalysisReport, out_dir: Path) -> Path:
    """Exports a thesis-ready Spanish Markdown report ready to copy into Google Docs or Word."""
    m = report.metadata
    g = report.global_remediation
    h = report.meyer_expectation.harmony
    s = report.meyer_expectation.structure_and_rhythm
    v = report.meyer_expectation.melody_and_voice
    t = report.timbre_degradation
    a = report.affective_profile

    lines = [
        f"# Reporte Musicológico — `{m.pair_id}`",
        "",
        f"- **Obra original:** {m.original_artist} — *{m.corpus_work}* ({m.original_year or 's/f'})",
        f"- **Remediación:** {m.remediation_artist} ({m.remediation_year or 's/f'}) · Subgénero: `{m.subgenre_tag}`",
        f"- **Clasificación afectiva:** **{a.regime_classification}** (Índice IEM: **{a.meyer_frustration_index:.1f} / 100**)",
        "",
        "## 1. Métricas Comparativas Principales",
        "",
        "| Dimensión | Métrica | Valor |",
        "|---|---|---|",
        f"| **Tempo y Pitch** | Variación de BPM / Ratio | `{g.slowdown_percent:+.2f}%` (`{g.tempo_ratio:.3f}×`, {g.tempo_original_bpm:.1f} → {g.tempo_remediation_bpm:.1f} BPM) |",
        f"| **Tempo y Pitch** | Desplazamiento tonal | `{g.pitch_shift_semitones:+.2f} st` (`{g.pitch_shift_cents:+.1f} cents`) · Varispeed acoplado: `{'Sí' if g.varispeed_coupled else 'No'}` |",
        f"| **Tonalidad** | Original → Remediación | `{g.key_original}` → `{g.key_remediation}` |",
        f"| **Armonía (Meyer)** | Estasis / Entropía | Índice `{h.harmonic_stasis_index:.2f}` ({h.harmonic_entropy_orig:.2f} → {h.harmonic_entropy_vw:.2f} bits) |",
        f"| **Armonía (Meyer)** | Truncamiento pre-cadencial | `{h.pre_cadential_loops_count}` bucles · Tasa de interrupción `{h.cadence_interruption_rate * 100:.0f}%` |",
        f"| **Estructura** | Bucles y micro-glitches | Recurrencia `{s.loop_recurrence_ratio * 100:.1f}%` (máx `{s.max_consecutive_loop_repeats}×`) · Glitches: `{s.micro_glitches_count}` |",
        f"| **Voz** | Despersonalización vocal | `ΔF₀ = {v.vocal_f0_shift_semitones:+.2f} st` · `ΔF₁ = {v.formant_f1_shift_pct:+.1f}%` · Índice `{v.vocal_depersonalization_index:.2f}` |",
        f"| **Timbre (Medio)** | Low-pass y Reverberación | `ΔCentroide = {t.spectral_centroid_delta_pct:+.1f}%` · `>4 kHz = {t.high_freq_energy_loss_db_gt4k:+.1f} dB` · `ΔRT₆₀ = {t.rt60_delta_sec:+.2f} s` |",
        "",
        "## 2. Segmentos Sampleados Detectados",
        "",
        "| # | Remediación (s) | Original (s) | Compases Orig. | Ratio | Bucle | Transición | Corte Cadencial |",
        "|---:|---|---|---|---:|---|---|---|",
    ]
    for seg in report.alignment_segments[:40]:
        cad = f"Sí (`{seg.truncated_target_chord}`)" if seg.truncates_cadence else "No"
        lines.append(
            f"| {seg.segment_id} | {seg.vw_start_sec:.2f}–{seg.vw_end_sec:.2f} | "
            f"{seg.orig_start_sec:.2f}–{seg.orig_end_sec:.2f} | `{seg.orig_bars}` | "
            f"{seg.local_tempo_ratio:.3f}× | `{seg.loop_cluster_id or '-'}` | `{seg.transition_type}` | {cad} |"
        )
    if a.interpretation_notes:
        lines.extend(["", "## 3. Lectura Interpretativa Automática", ""])
        lines.extend([f"- {n}" for n in a.interpretation_notes])

    out_path = out_dir / "summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
