"""Command-line interface for AnemoiaMIR (analyze, batch, doctor, demo-synthetic)."""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.table import Table

from anemoia_mir import __version__
from anemoia_mir.config import CorpusManifest, PairSpec, PipelineConfig, get_vram_usage_gb
from anemoia_mir.pipeline import analyze_pair
from anemoia_mir.reporting.exporters import export_corpus_summary_csv
from anemoia_mir.reporting.plots import plot_affective_radar
from anemoia_mir.schemas import PairAnalysisReport
from anemoia_mir.synthetic import generate_plastic_love_synthetic_benchmark

app = typer.Typer(
    name="anemoia-mir",
    help="Análisis musicológico MIR/DSP/DL: City Pop japonés → Vaporwave (Meyer 1956 · Bolter & Grusin 2011).",
    add_completion=False,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _print_report_summary(report: PairAnalysisReport) -> None:
    g = report.global_remediation
    h = report.meyer_expectation.harmony
    s = report.meyer_expectation.structure_and_rhythm
    v = report.meyer_expectation.melody_and_voice
    t = report.timbre_degradation
    a = report.affective_profile

    table = Table(title=f"Resumen Musicológico — {report.metadata.pair_id}")
    table.add_column("Dimensión", style="cyan", no_wrap=True)
    table.add_column("Métrica Clave", style="white")
    table.add_column("Valor", style="bold green")

    table.add_row("Tempo & Pitch", "ΔTempo / Ratio", f"{g.slowdown_percent:+.2f}% ({g.tempo_ratio:.3f}× | {g.tempo_original_bpm:.1f} → {g.tempo_remediation_bpm:.1f} BPM)")
    table.add_row("Tempo & Pitch", "ΔPitch (Varispeed)", f"{g.pitch_shift_semitones:+.2f} st ({g.pitch_shift_cents:+.1f} cents) | Acoplado: {'Sí' if g.varispeed_coupled else 'No'} (err {g.varispeed_coupling_error_cents:.1f} c)")
    table.add_row("Alineación", "Segmentos / Cobertura", f"{len(report.alignment_segments)} segs | Orig: {g.source_coverage_ratio * 100:.1f}% | Remed: {g.remediation_coverage_ratio * 100:.1f}%")
    table.add_row("Armonía (Meyer)", "Estasis / Cad. Truncadas", f"Estasis: {h.harmonic_stasis_index:.2f} | Bucles pre-cad.: {h.pre_cadential_loops_count} | Tasa interrup.: {h.cadence_interruption_rate * 100:.0f}%")
    table.add_row("Estructura", "Bucles / Glitches", f"Recurrencia: {s.loop_recurrence_ratio * 100:.1f}% (máx {s.max_consecutive_loop_repeats}×) | Glitches: {s.micro_glitches_count}")
    table.add_row("Voz", "ΔF0 / ΔFormante F1", f"F0: {v.vocal_f0_shift_semitones:+.2f} st | F1: {v.formant_f1_shift_pct:+.1f}% | Despers.: {v.vocal_depersonalization_index:.2f}")
    table.add_row("Timbre (Medio)", "ΔCentroide / ΔRT60", f"Cent.: {t.spectral_centroid_delta_pct:+.1f}% | >4kHz: {t.high_freq_energy_loss_db_gt4k:+.1f} dB | ΔRT60: {t.rt60_delta_sec:+.2f} s")
    table.add_row("Perfil Afectivo", "Índice IEM (0–100)", f"[bold magenta]{a.meyer_frustration_index:.1f}/100 — {a.regime_classification}[/bold magenta]")

    console.print(table)
    for note in a.interpretation_notes:
        console.print(f"  • {note}")


@app.command()
def doctor() -> None:
    """Verifica Python, CUDA, VRAM de RTX 3060, FFmpeg y dependencias opcionales DL."""
    console.print(f"[bold cyan]AnemoiaMIR v{__version__} — Diagnóstico de Entorno[/bold cyan]")
    table = Table()
    table.add_column("Componente", style="cyan")
    table.add_column("Estado", style="white")
    table.add_column("Detalle", style="dim")

    table.add_row("Python", "[green]OK[/green]", sys.version.split()[0])
    ff = shutil.which("ffmpeg")
    table.add_row("FFmpeg", "[green]OK[/green]" if ff else "[yellow]AUSENTE[/yellow]", ff or "Instalar para MP3/FLAC y Demucs")

    # Torch & CUDA
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = get_vram_usage_gb()
            vram_txt = f"{vram[1]:.2f} GB VRAM" if vram else ""
            table.add_row("PyTorch + CUDA", "[green]OK (GPU)[/green]", f"torch {torch.__version__} | {name} ({vram_txt})")
        else:
            table.add_row("PyTorch", "[yellow]SOLO CPU[/yellow]", f"torch {torch.__version__} (sin CUDA activo)")
    except ImportError:
        table.add_row("PyTorch", "[yellow]NO INSTALADO[/yellow]", "Requerido para Demucs/MERT/Beat This! (modo MVP funciona sin torch)")

    optional_mods = [
        ("demucs", "Separación 4 stems htdemucs_ft (~3.6 GB VRAM)"),
        ("beat_this", "Beat/downbeat tracking SOTA CPJKU (~0.5 GB VRAM)"),
        ("torchcrepe", "Contorno vocal F0 neuronal (~0.6 GB VRAM)"),
        ("parselmouth", "Formantes F1-F3 Praat (CPU)"),
        ("transformers", "Embeddings MERT-v1-95M para mallsoft (~1.4 GB VRAM)"),
        ("pretty_midi", "Exportación MIDI para MuseScore"),
    ]
    for mod, desc in optional_mods:
        try:
            __import__(mod)
            table.add_row(mod, "[green]OK[/green]", desc)
        except ImportError:
            table.add_row(mod, "[yellow]FALLBACK[/yellow]", f"Opcional — {desc}")

    console.print(table)


@app.command()
def analyze(
    orig: Path = typer.Option(..., "--orig", help="Ruta al audio original (City Pop)."),
    remed: Path = typer.Option(..., "--remed", help="Ruta a la remediación (Vaporwave / Future Funk)."),
    out: Path = typer.Option(Path("outputs/pair_run"), "--out", help="Carpeta de salida."),
    pair_id: str = typer.Option("plastic_love_pair", "--pair-id", help="Identificador único del par."),
    work: str = typer.Option("Plastic Love", "--work", help="Nombre de la obra original."),
    orig_artist: str = typer.Option("Mariya Takeuchi", "--orig-artist", help="Artista original."),
    remed_artist: str = typer.Option("Unknown Remediation", "--remed-artist", help="Artista de la remediación."),
    subgenre: str = typer.Option("vaporwave", "--subgenre", help="Etiqueta: classic_vaporwave | mallsoft | future_funk."),
    config: Optional[Path] = typer.Option(None, "--config", help="Archivo YAML de configuración."),
    mode: Literal["mvp", "full"] = typer.Option("full", "--mode", help="mvp (rápido CPU/HPSS) o full (Demucs + GPU)."),
    mert: bool = typer.Option(False, "--mert", help="Activar fusión con MERT-v1-95M para reverb extremo / mallsoft."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Analiza un par Original vs. Remediación y exporta JSON, CSV, gráficos 300 DPI, labels DAW y MIDI."""
    _configure_logging(verbose)
    cfg = PipelineConfig.from_yaml(config) if config else PipelineConfig()
    spec = PairSpec(
        pair_id=pair_id,
        corpus_work=work,
        original_artist=orig_artist,
        remediation_artist=remed_artist,
        subgenre_tag=subgenre,
        original_path=orig,
        remediation_path=remed,
    )
    console.print(f"[bold cyan]Analizando par:[/bold cyan] {pair_id} (modo={mode}, mert={mert})")
    report = analyze_pair(spec, out_dir=out, config=cfg, mode=mode, enable_mert=mert)
    _print_report_summary(report)
    console.print(f"\n[green]Artefactos generados en:[/green] {out.resolve()}")


@app.command()
def batch(
    manifest: Path = typer.Option(..., "--manifest", help="Manifiesto YAML del corpus (ej. configs/corpus_plastic_love.yaml)."),
    out: Path = typer.Option(Path("outputs/corpus_batch"), "--out", help="Directorio raíz de salidas."),
    mode: Literal["mvp", "full"] = typer.Option("full", "--mode"),
    mert: bool = typer.Option(False, "--mert"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Procesa un corpus completo definido en YAML y genera tabla maestra CSV + radar comparativo."""
    _configure_logging(verbose)
    corp = CorpusManifest.from_yaml(manifest)
    cfg = PipelineConfig.from_yaml(corp.config_profile) if (corp.config_profile and corp.config_profile.exists()) else PipelineConfig()

    out.mkdir(parents=True, exist_ok=True)
    reports: list[PairAnalysisReport] = []

    for spec in corp.pairs:
        if not spec.original_path.exists() or not spec.remediation_path.exists():
            console.print(f"[yellow]Omitiendo {spec.pair_id}: falta archivo de audio ({spec.original_path} / {spec.remediation_path}).[/yellow]")
            continue
        console.print(f"\n[bold cyan]>>> Procesando {spec.pair_id}[/bold cyan]")
        rep = analyze_pair(spec, out_dir=out / spec.pair_id, config=cfg, mode=mode, enable_mert=mert)
        _print_report_summary(rep)
        reports.append(rep)

    if reports:
        summary_csv = export_corpus_summary_csv(reports, out / "corpus_summary.csv")
        radar_png = plot_affective_radar(
            reports,
            out / "corpus_comparative_radar.png",
            dpi=cfg.reporting.dpi,
            title=f"Comparativa del Corpus — {corp.corpus_name}",
        )
        console.print(f"\n[bold green]Lote finalizado ({len(reports)} pares).[/bold green]")
        console.print(f"  • Tabla maestra CSV: {summary_csv}")
        console.print(f"  • Radar comparativo: {radar_png}")
    else:
        console.print("[yellow]No se procesó ningún par. Coloca tus WAV en data/raw/ según el manifiesto.[/yellow]")


@app.command("demo-synthetic")
def demo_synthetic(
    out: Path = typer.Option(Path("outputs/demo_plastic_love_synthetic"), "--out", help="Carpeta de salida del benchmark sintético."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Genera un benchmark sintético inspirado en Plastic Love (Vaporwave vs. Future Funk) y corre el pipeline completo."""
    _configure_logging(verbose)
    audio_dir = out / "synthetic_audio"
    console.print("[bold cyan]Generando benchmark sintético City Pop (102 BPM, F#m) → Vaporwave (0.80×) & Future Funk (1.16×)...[/bold cyan]")
    paths = generate_plastic_love_synthetic_benchmark(audio_dir)

    cfg = PipelineConfig()
    cfg.cache.enabled = False

    vw_spec = PairSpec(
        pair_id="plastic_love_synth_vaporwave",
        corpus_work="Plastic Love (Synthetic F#m)",
        original_artist="City Pop Synth Reference",
        original_year=1984,
        remediation_artist="Vaporwave 0.80x Pre-Cadential Loop",
        remediation_year=2016,
        subgenre_tag="classic_vaporwave",
        original_path=paths["original"],
        remediation_path=paths["vaporwave"],
    )
    ff_spec = PairSpec(
        pair_id="plastic_love_synth_futurefunk",
        corpus_work="Plastic Love (Synthetic F#m)",
        original_artist="City Pop Synth Reference",
        original_year=1984,
        remediation_artist="Future Funk 1.16x Control",
        remediation_year=2018,
        subgenre_tag="future_funk",
        original_path=paths["original"],
        remediation_path=paths["future_funk"],
    )

    rep_vw = analyze_pair(vw_spec, out_dir=out / "vaporwave", config=cfg, mode="mvp")
    _print_report_summary(rep_vw)

    rep_ff = analyze_pair(ff_spec, out_dir=out / "future_funk", config=cfg, mode="mvp")
    _print_report_summary(rep_ff)

    export_corpus_summary_csv([rep_vw, rep_ff], out / "corpus_comparison.csv")
    plot_affective_radar(
        [rep_vw, rep_ff],
        out / "comparison_radar_vw_vs_ff.png",
        dpi=300,
        title="Plastic Love (Benchmark Sintético): Vaporwave vs. Future Funk",
    )
    console.print(f"\n[bold green]Benchmark sintético completo en:[/bold green] {out.resolve()}")


if __name__ == "__main__":
    app()
