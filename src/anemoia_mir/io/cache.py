"""Persistent disk caching for separated stems and precomputed spectral matrices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

STEM_NAMES = ("vocals", "drums", "bass", "other")


class StemCache:
    """Stores separated 4-stem WAV files keyed by track SHA-256 and backend tag."""

    def __init__(self, root_dir: Path | str, enabled: bool = True) -> None:
        self.root_dir = Path(root_dir)
        self.enabled = enabled
        if self.enabled:
            self.root_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, sha256: str, backend_tag: str) -> Path:
        return self.root_dir / f"{sha256[:16]}_{backend_tag}"

    def has_stems(self, sha256: str, backend_tag: str) -> bool:
        if not self.enabled:
            return False
        d = self._entry_dir(sha256, backend_tag)
        return all((d / f"{s}.wav").exists() for s in STEM_NAMES)

    def load_stems(self, sha256: str, backend_tag: str) -> dict[str, np.ndarray]:
        d = self._entry_dir(sha256, backend_tag)
        stems: dict[str, np.ndarray] = {}
        for name in STEM_NAMES:
            data, _ = sf.read(str(d / f"{name}.wav"), always_2d=True, dtype="float32")
            stems[name] = data.T  # (2, n_samples)
        return stems

    def save_stems(
        self, sha256: str, backend_tag: str, stems: dict[str, np.ndarray], sr: int
    ) -> None:
        if not self.enabled:
            return
        d = self._entry_dir(sha256, backend_tag)
        d.mkdir(parents=True, exist_ok=True)
        for name in STEM_NAMES:
            arr = stems[name]
            # soundfile expects (n_samples, n_channels)
            sf.write(str(d / f"{name}.wav"), arr.T, sr, subtype="PCM_24")
