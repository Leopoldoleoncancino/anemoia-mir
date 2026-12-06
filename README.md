# AnemoiaMIR

**Pipeline de Análisis Musicológico Computacional (MIR · DSP · Audio Deep Learning)** para la investigación:
> *"Transformación afectiva del City Pop japonés en el Vaporwave mediante la frustración de expectativas musicales"* — Leopoldo Leon Cancino.

Operacionaliza la **Teoría de la Expectativa de Leonard B. Meyer (1956)** y el concepto de **Remediación (Bolter & Grusin, 2011)** para analizar cuantitativamente cómo la ralentización (*varispeed*), el *looping* pre-cadencial, la fragmentación/despersonalización vocal y la degradación del medio transforman la euforia (*Sehnsucht*) del *City Pop* (p. ej. *Plastic Love* de Mariya Takeuchi, *Stay With Me* de Miki Matsubara) en melancolía (*Anemoia*).

---

## Arquitectura Optimizada para Windows 11 + NVIDIA RTX 3060 (12 GB VRAM)

| Etapa | Módulo | Tecnología | Pico VRAM |
|---|---|---|---:|
| **0. Ingesta** | `io/audio_loader.py` | `soundfile`, `soxr` (44.1 kHz), `pyloudnorm` (-14 LUFS) | 0 GB (CPU) |
| **1. Stems** | `separation/demucs_runner.py` | `demucs` (`htdemucs_ft`, `--segment 7`, `fp16`) + caché SHA-256 *(fallback HPSS en modo MVP)* | ~3.6 GB |
| **2. Alineación** | `alignment/` | CQT 36 bins/octava (33.3 cents/bin) + **CSM + Path-SDTW / Smith-Waterman (`numba`)** + opcional `MERT-v1-95M` (`fp16`) | 0–1.4 GB |
| **3. Sintaxis Meyer** | `syntax/` | `Beat This!` / `librosa`, 72 acordes de 7ª (`maj7`/`m7`/`7`/`m7b5`) + detector de **truncamiento pre-cadencial**, SSM + micro-glitches, `torchcrepe`/`pYIN` + `Parselmouth`/LPC (ΔF0 vs ΔFormantes) | 0–1.1 GB |
| **4. Timbre & Medio** | `timbre/` | Comparación **pareada segmento-a-segmento**: ΔCentroide, ΔRoll-off 85/95%, pérdida >4 kHz, ΔSpectral Tilt, **ΔRT₆₀ y ΔDRR**, noise floor, stereo width y *wow & flutter* (0.5–6 Hz) | 0 GB (CPU) |
| **5. Reportes & DAW** | `reporting/` | JSON validado (Pydantic v2), CSV estadístico, **5 figuras 300 DPI**, **etiquetas Audacity (`.txt`)**, **regiones Reaper (`.csv`)** y **acordes MIDI para MuseScore** | 0 GB (CPU) |

> **Gestión de VRAM:** Cada etapa GPU corre dentro de `cuda_stage(...)`, liberando los pesos con `torch.cuda.empty_cache()` antes de cargar el modelo siguiente. Nunca coexisten dos modelos de Deep Learning en memoria.

---

## Instalación Rápida en Tu PC (Windows 11 + RTX 3060)

```powershell
git clone https://github.com/Leopoldoleoncancino/anemoia-mir.git
cd anemoia-mir

# Instalador todo-en-uno (crea .venv, instala PyTorch CUDA 12.1, Demucs, Parselmouth, Beat This! y verifica tu GPU)
powershell -ExecutionPolicy Bypass -File .\scripts\setup_win11_3060.ps1
```

Para activar el entorno después:
```powershell
.\.venv\Scripts\Activate.ps1
anemoia-mir doctor
```

---

## Cómo Analizar *Plastic Love* y Sus Remixes

### 1. Prueba de un solo par (Original vs. Remix Vaporwave)
Coloca tus archivos en `data\raw\plastic_love\` y ejecuta:

```powershell
# Modo completo en RTX 3060 (usa Demucs htdemucs_ft + Beat This! + Parselmouth + torchcrepe)
anemoia-mir analyze `
  --orig "data\raw\plastic_love\original_plastic_love_1984.wav" `
  --remed "data\raw\plastic_love\remix_vaporwave_01.wav" `
  --pair-id "plastic_love_vw01" `
  --work "Plastic Love" `
  --orig-artist "Mariya Takeuchi" `
  --remed-artist "Nombre del Remix" `
  --subgenre "classic_vaporwave" `
  --mode full `
  --out "outputs\plastic_love_vw01"
```

* **¿El remix tiene reverb extremo (*mallsoft*) o *bitcrush* muy pesado?** Añade la bandera `--mert` para activar la fusión con embeddings `MERT-v1-95M` (~1.4 GB VRAM).
* **¿Quieres una prueba ultra-rápida en segundos (sin separar stems con Demucs)?** Usa `--mode mvp`.
* **Atajo Windows PowerShell (abre la carpeta de resultados al terminar):**
  ```powershell
  .\scripts\analyze_single_pair.ps1 `
    -Orig "data\raw\plastic_love\original_plastic_love_1984.wav" `
    -Remed "data\raw\plastic_love\remix_vaporwave_01.wav" `
    -PairId "plastic_love_vw01"
  ```

### 2. Análisis por lotes de todas las remediaciones de *Plastic Love*
Edita [`configs/corpus_plastic_love.yaml`](configs/corpus_plastic_love.yaml) (o [`configs/corpus_full_thesis.yaml`](configs/corpus_full_thesis.yaml) para las 4 obras de la tesis) con las rutas de tus remixes y ejecuta doble clic en `scripts\run_plastic_love_win11.bat` o corre:

```powershell
anemoia-mir batch --manifest configs\corpus_plastic_love.yaml --out outputs\corpus_plastic_love --mode full
```

Esto genera:
* `outputs/corpus_plastic_love/corpus_summary.csv` — Tabla comparativa lista para SPSS / R / Excel / Pandas.
* `outputs/corpus_plastic_love/corpus_comparative_radar.png` — Gráfico radar superpuesto comparando todos los remixes en los 5 ejes afectivo-técnicos.
* Una subcarpeta por remix con sus 5 figuras 300 DPI, `report.json`, **`summary.md`** (tablas listas para copiar en tu tesis/Google Doc), etiquetas para **Audacity** (`Archivo → Importar → Etiquetas`), regiones para **Reaper** y acordes `.mid` para **MuseScore**.

### 3. Benchmark sintético reproducible (sin archivos externos)
```powershell
anemoia-mir demo-synthetic --out outputs\demo_plastic_love_synthetic
pytest
```
