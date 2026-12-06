"""Configuration loading and GPU/VRAM lifecycle management for RTX 3060 12 GB."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class HardwareConfig(BaseModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    fp16: bool = True
    empty_cache_between_stages: bool = True
    num_workers: int = 4


class AudioConfig(BaseModel):
    sample_rate: int = 44100
    target_lufs: float = -14.0
    normalize_loudness: bool = True


class CacheConfig(BaseModel):
    enabled: bool = True
    stems_dir: Path = Path("data/cache_stems")
    features_dir: Path = Path("data/cache_features")


class SeparationConfig(BaseModel):
    backend: Literal["auto", "demucs", "hpss"] = "auto"
    demucs_model: str = "htdemucs_ft"
    demucs_segment: int = 7
    demucs_shifts: int = 1


class AlignmentConfig(BaseModel):
    cqt_bins_per_octave: int = 36
    cqt_n_octaves: int = 6
    cqt_hop_length: int = 2048
    max_pitch_shift_semitones: int = 12
    tempo_ratio_min: float = 0.50
    tempo_ratio_max: float = 1.45
    min_segment_sec: float = 1.2
    micro_glitch_max_sec: float = 1.0
    min_csm_confidence: float = 0.42
    use_mert: bool = False
    mert_model_id: str = "m-a-p/MERT-v1-95M"


class SyntaxConfig(BaseModel):
    beat_backend: Literal["auto", "beat_this", "librosa"] = "auto"
    chord_vocabulary: Literal["triads", "sevenths"] = "sevenths"
    vocal_f0_backend: Literal["auto", "torchcrepe", "pyin"] = "auto"
    formant_backend: Literal["auto", "parselmouth", "lpc"] = "auto"
    cadence_lookahead_sec: float = 2.5


class TimbreConfig(BaseModel):
    n_fft: int = 4096
    hop_length: int = 512
    high_freq_cutoff_hz: float = 4000.0
    wow_flutter_band_hz: tuple[float, float] = (0.5, 6.0)


class ReportingConfig(BaseModel):
    dpi: int = 300
    export_formats: list[str] = Field(
        default_factory=lambda: ["json", "csv", "audacity", "reaper", "midi", "plots"]
    )


class PipelineConfig(BaseModel):
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    syntax: SyntaxConfig = Field(default_factory=SyntaxConfig)
    timbre: TimbreConfig = Field(default_factory=TimbreConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "PipelineConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def apply_mode(self, mode: Literal["mvp", "full"]) -> "PipelineConfig":
        """Adjusts backends for fast MVP CPU testing vs full GPU RTX 3060 run."""
        cfg = self.model_copy(deep=True)
        if mode == "mvp":
            cfg.separation.backend = "hpss"
            cfg.alignment.use_mert = False
            cfg.syntax.beat_backend = "librosa"
            cfg.syntax.vocal_f0_backend = "pyin"
            cfg.syntax.formant_backend = "lpc"
        elif mode == "full":
            cfg.separation.backend = "auto"
            cfg.alignment.use_mert = False  # enabled explicitly via --mert if mallsoft/extreme reverb
            cfg.syntax.beat_backend = "auto"
            cfg.syntax.vocal_f0_backend = "auto"
            cfg.syntax.formant_backend = "auto"
        return cfg


class PairSpec(BaseModel):
    pair_id: str
    corpus_work: str = "Plastic Love"
    original_artist: str = "Mariya Takeuchi"
    original_year: int | None = 1984
    remediation_artist: str = "Unknown Remediation"
    remediation_year: int | None = None
    subgenre_tag: str = "vaporwave"
    original_path: Path
    remediation_path: Path
    notes: str = ""


class CorpusManifest(BaseModel):
    corpus_name: str
    config_profile: Path | None = None
    pairs: list[PairSpec]

    @classmethod
    def from_yaml(cls, path: Path | str) -> "CorpusManifest":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)


def resolve_torch_device(preferred: Literal["auto", "cuda", "cpu"] = "auto") -> str:
    """Returns 'cuda' when requested/auto and PyTorch CUDA is available, else 'cpu'."""
    if preferred == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def get_vram_usage_gb() -> tuple[float, float] | None:
    """Returns (allocated_gb, total_gb) on CUDA device 0, or None on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated(0) / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return round(alloc, 3), round(total, 2)
    except Exception:
        pass
    return None


@contextmanager
def cuda_stage(stage_name: str, empty_cache: bool = True) -> Iterator[str]:
    """Context manager enforcing sequential GPU execution and deterministic VRAM cleanup."""
    device = resolve_torch_device("auto")
    vram_before = get_vram_usage_gb()
    if vram_before is not None:
        logger.info("[%s] start on CUDA (VRAM %.2f/%.2f GB)", stage_name, *vram_before)
    else:
        logger.info("[%s] start on CPU", stage_name)
    try:
        yield device
    finally:
        gc.collect()
        if empty_cache:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
        vram_after = get_vram_usage_gb()
        if vram_after is not None:
            logger.info("[%s] done (VRAM %.2f/%.2f GB)", stage_name, *vram_after)
