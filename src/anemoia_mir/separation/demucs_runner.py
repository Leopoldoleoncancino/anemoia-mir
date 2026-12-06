"""Source separation runner: Demucs htdemucs_ft (CUDA 12 GB optimized) + HPSS fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from anemoia_mir.config import SeparationConfig, cuda_stage, resolve_torch_device
from anemoia_mir.io.audio_loader import AudioTrack
from anemoia_mir.io.cache import StemCache

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SeparatedStems:
    vocals: np.ndarray  # (2, N)
    drums: np.ndarray  # (2, N)
    bass: np.ndarray  # (2, N)
    other: np.ndarray  # (2, N)
    sr: int
    backend_used: str

    def harmonic_mix_mono(self) -> np.ndarray:
        """Harmonic accompaniment (other + bass) as mono float32 for chord recognition."""
        return np.mean(self.other + self.bass, axis=0).astype(np.float32)

    def pitched_mix_mono(self) -> np.ndarray:
        """All pitched sources (vocals + other + bass, drums excluded) for crisp sample alignment."""
        return np.mean(self.vocals + self.other + self.bass, axis=0).astype(np.float32)

    def vocals_mono(self) -> np.ndarray:
        return np.mean(self.vocals, axis=0).astype(np.float32)

    def drums_mono(self) -> np.ndarray:
        return np.mean(self.drums, axis=0).astype(np.float32)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "vocals": self.vocals,
            "drums": self.drums,
            "bass": self.bass,
            "other": self.other,
        }


def _demucs_available() -> bool:
    try:
        import demucs.apply  # noqa: F401
        import demucs.pretrained  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _separate_hpss_fallback(track: AudioTrack) -> dict[str, np.ndarray]:
    """Fast DSP pseudo-stem separator (HPSS + Mid/Side & band split) for MVP/CPU runs."""
    sr = track.sr
    left, right = track.stereo[0], track.stereo[1]

    # Harmonic-percussive separation per channel (hop=1024, kernel=17 is ~5x faster on 44.1 kHz)
    harm_l, perc_l = librosa.effects.hpss(left, kernel_size=17, hop_length=1024, margin=(1.5, 2.0))
    harm_r, perc_r = librosa.effects.hpss(right, kernel_size=17, hop_length=1024, margin=(1.5, 2.0))

    drums = np.vstack([perc_l, perc_r]).astype(np.float32)
    harm = np.vstack([harm_l, harm_r]).astype(np.float32)

    # Low-pass < 220 Hz for bass
    sos_bass = butter(4, 220.0, btype="lowpass", fs=sr, output="sos")
    bass = np.vstack([sosfiltfilt(sos_bass, harm[0]), sosfiltfilt(sos_bass, harm[1])]).astype(
        np.float32
    )

    upper_harm = harm - bass
    # Mid channel (center-panned 260 Hz - 3800 Hz) approximates lead vocals in 80s stereo mixes
    mid = 0.5 * (upper_harm[0] + upper_harm[1])
    side = 0.5 * (upper_harm[0] - upper_harm[1])

    sos_vox = butter(4, [260.0, 3800.0], btype="bandpass", fs=sr, output="sos")
    vox_mono = sosfiltfilt(sos_vox, mid).astype(np.float32)
    vocals = np.vstack([vox_mono, vox_mono])

    # Residual harmonic instruments (synths, guitars, keyboards, brass)
    mid_res = mid - vox_mono
    other = np.vstack([mid_res + side, mid_res - side]).astype(np.float32)

    return {"vocals": vocals, "drums": drums, "bass": bass, "other": other}


def _separate_demucs(
    track: AudioTrack,
    cfg: SeparationConfig,
    device_pref: str = "auto",
    use_fp16: bool = True,
    empty_cache: bool = True,
) -> dict[str, np.ndarray]:
    """Runs Demucs (htdemucs_ft) with chunked segmenting safe for RTX 3060 12 GB VRAM."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = resolve_torch_device(device_pref)  # type: ignore[arg-type]
    with cuda_stage(f"demucs:{cfg.demucs_model}", empty_cache=empty_cache):
        model = get_model(cfg.demucs_model)
        model.to(device)
        model.eval()

        # Demucs expects shape (batch, channels, samples) at model.samplerate (44100 Hz)
        wav = torch.from_numpy(track.stereo).unsqueeze(0).to(device=device, dtype=torch.float32)

        with torch.no_grad():
            if device == "cuda" and use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    sources = apply_model(
                        model,
                        wav,
                        shifts=cfg.demucs_shifts,
                        split=True,
                        overlap=0.25,
                        segment=cfg.demucs_segment,
                        progress=False,
                        device=device,
                    )
            else:
                sources = apply_model(
                    model,
                    wav,
                    shifts=cfg.demucs_shifts,
                    split=True,
                    overlap=0.25,
                    segment=cfg.demucs_segment,
                    progress=False,
                    device=device,
                )

        # sources shape: (1, n_sources, 2, n_samples)
        sources_np = sources.squeeze(0).float().cpu().numpy()
        source_names = list(model.sources)
        stems = {
            name: sources_np[source_names.index(name)].astype(np.float32)
            for name in ("vocals", "drums", "bass", "other")
        }

        del model, wav, sources
        return stems


def separate_track(
    track: AudioTrack,
    cfg: SeparationConfig,
    cache: StemCache | None = None,
    device_pref: str = "auto",
    use_fp16: bool = True,
    empty_cache: bool = True,
) -> SeparatedStems:
    """Separates track into 4 stems using cache + configured backend with clean fallback."""
    use_demucs = (cfg.backend == "demucs") or (cfg.backend == "auto" and _demucs_available())
    if cfg.backend == "demucs" and not _demucs_available():
        logger.warning("Demucs requested but not installed; falling back to HPSS pseudo-stems.")
        use_demucs = False

    backend_tag = f"demucs_{cfg.demucs_model}" if use_demucs else "hpss_dsp"

    if cache is not None and cache.has_stems(track.sha256, backend_tag):
        logger.info("Loaded cached stems (%s) for %s", backend_tag, track.path.name)
        stems = cache.load_stems(track.sha256, backend_tag)
    elif use_demucs:
        stems = _separate_demucs(
            track,
            cfg=cfg,
            device_pref=device_pref,
            use_fp16=use_fp16,
            empty_cache=empty_cache,
        )
        if cache is not None:
            cache.save_stems(track.sha256, backend_tag, stems, track.sr)
    else:
        stems = _separate_hpss_fallback(track)
        if cache is not None:
            cache.save_stems(track.sha256, backend_tag, stems, track.sr)

    return SeparatedStems(
        vocals=stems["vocals"],
        drums=stems["drums"],
        bass=stems["bass"],
        other=stems["other"],
        sr=track.sr,
        backend_used=backend_tag,
    )
