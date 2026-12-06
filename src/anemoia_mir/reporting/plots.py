"""Academic 300 DPI figures for thesis & comparative musicological analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anemoia_mir.alignment.path_sdtw import AlignmentResult
from anemoia_mir.schemas import PairAnalysisReport
from anemoia_mir.syntax.loops_ssm import SSMAnalysisResult
from anemoia_mir.timbre.spectral_loss import SpectralLossResult


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
        }
    )


def plot_alignment_csm(
    alignment: AlignmentResult,
    report: PairAnalysisReport,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Figure 1: Cross-Similarity Matrix (CSM) with detected sample diagonals and cadence cuts."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    extent = [
        float(alignment.orig_times[0]) if len(alignment.orig_times) else 0.0,
        float(alignment.orig_times[-1]) if len(alignment.orig_times) else 1.0,
        float(alignment.vw_times[0]) if len(alignment.vw_times) else 0.0,
        float(alignment.vw_times[-1]) if len(alignment.vw_times) else 1.0,
    ]
    csm_disp = alignment.csm.T
    if csm_disp.shape[0] > 1200 or csm_disp.shape[1] > 1200:
        step_y = max(1, csm_disp.shape[0] // 1200)
        step_x = max(1, csm_disp.shape[1] // 1200)
        csm_disp = csm_disp[::step_y, ::step_x]

    im = ax.imshow(
        csm_disp,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=float(np.percentile(csm_disp, 40)),
        vmax=float(np.percentile(csm_disp, 99.5)),
    )

    palette = ["#00e5ff", "#76ff03", "#ffea00", "#ff6d00", "#e040fb", "#18ffff"]
    cluster_colors: dict[str, str] = {}

    for seg, raw in zip(report.alignment_segments, alignment.segments, strict=True):
        if seg.loop_cluster_id:
            if seg.loop_cluster_id not in cluster_colors:
                cluster_colors[seg.loop_cluster_id] = palette[len(cluster_colors) % len(palette)]
            col = cluster_colors[seg.loop_cluster_id]
            lbl = f"Bucle {seg.loop_cluster_id}" if not seg.is_loop_repetition else None
        else:
            col = "#ffffff"
            lbl = "Segmento único" if seg.segment_id == 1 else None

        ax.plot(
            alignment.orig_times[raw.path_orig_frames],
            alignment.vw_times[raw.path_vw_frames],
            color=col,
            linewidth=2.3,
            label=lbl,
        )
        if seg.truncates_cadence:
            ax.scatter(
                [seg.orig_end_sec],
                [seg.vw_end_sec],
                color="#ff1744",
                edgecolors="#ffffff",
                s=55,
                marker="X",
                zorder=5,
                label="Corte pre-cadencial (Meyer)" if seg.segment_id == 1 else None,
            )

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    unique_leg = dict(zip(labels, handles, strict=True))
    if unique_leg:
        ax.legend(unique_leg.values(), unique_leg.keys(), loc="upper right", fontsize=8.5, framealpha=0.88)

    g = report.global_remediation
    ax.set_xlabel(f"Tiempo Original: {report.metadata.corpus_work} (s)")
    ax.set_ylabel("Tiempo Remediación (s)")
    ax.set_title(
        f"Mapa de Alineación CSM — {report.metadata.pair_id}\n"
        f"ΔTempo: {g.slowdown_percent:+.1f}% ({g.tempo_ratio:.2f}×) | ΔPitch: {g.pitch_shift_semitones:+.2f} st "
        f"({g.pitch_shift_cents:+.0f} cents) | Cobertura orig: {g.source_coverage_ratio * 100:.0f}%"
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Similitud CQT compensada")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_ssm_comparison(
    ssm_res: SSMAnalysisResult,
    report: PairAnalysisReport,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Figure 2: Side-by-side Self-Similarity Matrices (Teleology vs. Block Stasis)."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={"wspace": 0.24})

    orig_dur = report.metadata.original_duration_sec
    vw_dur = report.metadata.remediation_duration_sec

    axes[0].imshow(
        ssm_res.ssm_orig, origin="lower", aspect="auto", extent=[0, orig_dur, 0, orig_dur], cmap="viridis"
    )
    axes[0].set_title(
        f"SSM Original — {report.metadata.corpus_work}\n"
        f"(Progresión narrativa | Entropía: {report.meyer_expectation.harmony.harmonic_entropy_orig:.2f} bits)",
        fontsize=10,
    )
    axes[0].set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Tiempo (s)")

    im2 = axes[1].imshow(
        ssm_res.ssm_vw, origin="lower", aspect="auto", extent=[0, vw_dur, 0, vw_dur], cmap="viridis"
    )
    axes[1].set_title(
        f"SSM Remediación — {report.metadata.pair_id}\n"
        f"(Recurrencia bucles: {report.meyer_expectation.structure_and_rhythm.loop_recurrence_ratio * 100:.0f}% | "
        f"Entropía: {report.meyer_expectation.harmony.harmonic_entropy_vw:.2f} bits)",
        fontsize=10,
    )
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Tiempo (s)")

    fig.colorbar(im2, ax=axes.ravel().tolist(), shrink=0.85, label="Auto-similitud armónica")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spectral_degradation(
    spec: SpectralLossResult,
    report: PairAnalysisReport,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Figure 3: Paired average power spectra (Original vs Remediation) and Δ dB curve."""
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]})

    mask = (spec.freqs_hz >= 40.0) & (spec.freqs_hz <= 16000.0)
    f = spec.freqs_hz[mask]
    o_db = spec.orig_mean_db[mask]
    v_db = spec.vw_mean_db[mask]
    diff_db = v_db - o_db

    ax1.semilogx(f, o_db, label="Original (City Pop)", color="#1976d2", linewidth=1.8)
    ax1.semilogx(f, v_db, label="Remediación", color="#d81b60", linewidth=1.8)
    ax1.axvline(spec.spectral_centroid_orig_hz, color="#1976d2", linestyle="--", alpha=0.75, label=f"Centroide Orig ({spec.spectral_centroid_orig_hz:.0f} Hz)")
    ax1.axvline(spec.spectral_centroid_vw_hz, color="#d81b60", linestyle="--", alpha=0.75, label=f"Centroide Remed ({spec.spectral_centroid_vw_hz:.0f} Hz)")
    ax1.set_ylabel("Potencia normalizada (dB)")
    ax1.set_title(
        f"Degradación Espectral Pareada (Bolter & Grusin) — {report.metadata.pair_id}\n"
        f"ΔCentroide: {spec.spectral_centroid_delta_pct:+.1f}% | Pérdida >4 kHz: {spec.high_freq_energy_loss_db_gt4k:+.1f} dB | "
        f"ΔRT60: {report.timbre_degradation.rt60_delta_sec:+.2f} s"
    )
    ax1.legend(loc="lower left", fontsize=8.5, ncol=2)

    ax2.semilogx(f, diff_db, color="#6a1b9a", linewidth=1.6)
    ax2.axhline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    ax2.fill_between(f, diff_db, 0.0, where=(diff_db < 0), color="#d81b60", alpha=0.22, label="Atenuación (low-pass)")
    ax2.fill_between(f, diff_db, 0.0, where=(diff_db >= 0), color="#1976d2", alpha=0.18, label="Refuerzo relativo")
    ax2.set_xlabel("Frecuencia (Hz, escala log)")
    ax2.set_ylabel("Δ Espectro (dB)")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_meyer_timeline(
    report: PairAnalysisReport,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Figure 4: Structural timeline showing sampled original bars, loops, and Meyer cadence truncations."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10.5, 4.2))

    palette = ["#5c6bc0", "#26a69a", "#ffa726", "#ab47bc", "#42a5f5"]
    cluster_colors: dict[str, str] = {}

    for seg in report.alignment_segments:
        cid = seg.loop_cluster_id
        if cid:
            if cid not in cluster_colors:
                cluster_colors[cid] = palette[len(cluster_colors) % len(palette)]
            col = cluster_colors[cid]
        else:
            col = "#90a4ae"

        dur = seg.vw_end_sec - seg.vw_start_sec
        ax.barh(
            y=0.5,
            width=dur,
            left=seg.vw_start_sec,
            height=0.45,
            color=col,
            edgecolor="#222222",
            linewidth=0.9,
            alpha=0.88,
        )
        if dur >= 2.2:
            txt = f"{cid or 'S' + str(seg.segment_id)}\nc.{seg.orig_bars}"
            ax.text(
                seg.vw_start_sec + dur * 0.5,
                0.5,
                txt,
                ha="center",
                va="center",
                fontsize=7.8,
                color="#ffffff",
                fontweight="bold",
            )
        if seg.truncates_cadence:
            ax.scatter([seg.vw_end_sec], [0.80], color="#e53935", marker="v", s=55, zorder=5)
            ax.text(
                seg.vw_end_sec,
                0.86,
                "Corte\ncad.",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#c62828",
            )

    ax.set_xlim(0, max(1.0, report.metadata.remediation_duration_sec))
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([])
    ax.set_xlabel("Línea de tiempo de la Remediación (s)")
    ax.set_title(
        f"Línea de Tiempo Sintáctica (Meyer, 1956) — {report.metadata.pair_id}\n"
        f"Índice IEM: {report.affective_profile.meyer_frustration_index:.1f}/100 | "
        f"Estasis armónica: {report.meyer_expectation.harmony.harmonic_stasis_index:.2f} | "
        f"Bucles pre-cadenciales: {report.meyer_expectation.harmony.pre_cadential_loops_count}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_affective_radar(
    reports: list[PairAnalysisReport],
    out_path: Path,
    dpi: int = 300,
    title: str | None = None,
) -> Path:
    """Figure 5: 5-axis Affective-Technical Radar (supports single pair or multi-remix overlay)."""
    _setup_style()
    labels = [
        "Inhibición\nMotriz",
        "Estasis\nArmónica",
        "Fragmentación\n& Glitch",
        "Despersonaliz.\nVocal",
        "Opacidad\nMediática",
    ]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.8, 6.2), subplot_kw={"polar": True})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=8, color="#666666")

    colors = ["#7b1fa2", "#00897b", "#f4511e", "#1976d2", "#c2185b"]
    for idx, rep in enumerate(reports):
        axes_vals = rep.affective_profile.axes_0_to_100
        vals = [
            axes_vals.motor_inhibition,
            axes_vals.harmonic_stasis,
            axes_vals.fragmentation_glitch,
            axes_vals.vocal_depersonalization,
            axes_vals.media_opacity,
        ]
        vals += vals[:1]
        col = colors[idx % len(colors)]
        lbl = f"{rep.metadata.pair_id} (IEM={rep.affective_profile.meyer_frustration_index:.1f})"
        ax.plot(angles, vals, color=col, linewidth=2.2, label=lbl)
        ax.fill(angles, vals, color=col, alpha=0.18)

    ax.set_title(
        title or f"Perfil Afectivo-Técnico (Meyer / Bolter & Grusin)\n{reports[0].affective_profile.regime_classification}",
        pad=20,
        fontsize=11,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path
