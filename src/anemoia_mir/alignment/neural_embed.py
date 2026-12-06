"""Optional MERT-v1-95M neural audio embeddings for extreme reverb / mallsoft robustness."""

from __future__ import annotations

import logging

import numpy as np
import soxr

from anemoia_mir.config import cuda_stage, resolve_torch_device

logger = logging.getLogger(__name__)


def mert_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def extract_mert_embeddings(
    y_mono: np.ndarray,
    sr: int,
    target_n_frames: int,
    model_id: str = "m-a-p/MERT-v1-95M",
    device_pref: str = "auto",
    use_fp16: bool = True,
    empty_cache: bool = True,
) -> np.ndarray | None:
    """
    Extracts L2-normalized MERT-v1-95M embeddings (~1.4 GB VRAM in fp16 on RTX 3060)
    resampled to match the CQT frame timeline (target_n_frames).
    Returns None gracefully if transformers/torch are unavailable or offline.
    """
    if not mert_available():
        logger.info("MERT dependencies not installed; skipping neural embedding fusion.")
        return None

    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    device = resolve_torch_device(device_pref)  # type: ignore[arg-type]
    mert_sr = 24000
    y_24k = soxr.resample(y_mono, sr, mert_sr, quality="HQ").astype(np.float32)

    try:
        with cuda_stage(f"mert:{model_id}", empty_cache=empty_cache):
            processor = Wav2Vec2FeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
            model.to(device)
            model.eval()

            # Process in 15-second chunks so VRAM stays strictly <= 1.5 GB even on 8-min tracks
            chunk_samples = 15 * mert_sr
            chunks_emb: list[np.ndarray] = []

            for start in range(0, len(y_24k), chunk_samples):
                chunk = y_24k[start : start + chunk_samples]
                if len(chunk) < mert_sr // 4:
                    continue
                inputs = processor(chunk, sampling_rate=mert_sr, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    if device == "cuda" and use_fp16:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            out = model(**inputs, output_hidden_states=True)
                    else:
                        out = model(**inputs, output_hidden_states=True)
                    # Middle-to-upper layer (layer 6-8) captures harmonic/structural invariance best
                    hs = out.hidden_states
                    layer_idx = min(7, len(hs) - 1)
                    emb = hs[layer_idx].squeeze(0).float().cpu().numpy()  # (T_chunk, D)
                    chunks_emb.append(emb)

            del model, processor

        if not chunks_emb:
            return None

        full_emb = np.vstack(chunks_emb)  # (T_total, D)
        # Interpolate time axis to match CQT target_n_frames
        src_t = np.linspace(0.0, 1.0, full_emb.shape[0])
        dst_t = np.linspace(0.0, 1.0, target_n_frames)
        aligned = np.empty((full_emb.shape[1], target_n_frames), dtype=np.float32)
        for d in range(full_emb.shape[1]):
            aligned[d] = np.interp(dst_t, src_t, full_emb[:, d])

        norms = np.linalg.norm(aligned, axis=0, keepdims=True) + 1e-8
        return (aligned / norms).astype(np.float32)
    except Exception as exc:
        logger.warning("MERT extraction failed (%s); continuing with CQT-only CSM.", exc)
        return None
