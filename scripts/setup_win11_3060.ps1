<#
.SYNOPSIS
    Instalador automático de AnemoiaMIR para Windows 11 + NVIDIA RTX 3060 (12 GB VRAM).
.DESCRIPTION
    Crea un entorno virtual Python (.venv), instala PyTorch con CUDA 12.1,
    las dependencias MIR/DSP/DL (Demucs, torchcrepe, Parselmouth, Transformers, Beat This!)
    y ejecuta el diagnóstico de hardware (`anemoia-mir doctor`).
#>

param(
    [switch]$Minimal,          # Solo instala el núcleo MVP (sin Demucs/PyTorch CUDA)
    [switch]$SkipBeatThis      # Omite instalación git de beat-this
)

$ErrorActionPreference = "Stop"

Write-Host "=== AnemoiaMIR Setup (Windows 11 + RTX 3060 12 GB) ===" -ForegroundColor Cyan

# 1. Verificar Python
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python no encontrado en PATH. Instala Python 3.11 o 3.12 desde python.org."
}
$pyVer = & python --version
Write-Host "[OK] $pyVer" -ForegroundColor Green

# 2. Verificar FFmpeg (necesario para leer MP3/FLAC/M4A y para Demucs)
$ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ff) {
    Write-Warning "FFmpeg no encontrado en PATH. Recomendado instalar: winget install Gyan.FFmpeg"
} else {
    Write-Host "[OK] FFmpeg detectado." -ForegroundColor Green
}

# 3. Crear entorno virtual .venv
if (-not (Test-Path ".venv")) {
    Write-Host "[*] Creando entorno virtual .venv..." -ForegroundColor Yellow
    & python -m venv .venv
}

$venvPy = ".\.venv\Scripts\python.exe"
$venvPip = ".\.venv\Scripts\pip.exe"

Write-Host "[*] Actualizando pip, wheel y setuptools..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip wheel setuptools

# 4. Instalar PyTorch CUDA 12.1 (compatible con RTX 3060 Ampere sm_86)
if (-not $Minimal) {
    Write-Host "[*] Instalando PyTorch + torchaudio (CUDA 12.1 para RTX 3060)..." -ForegroundColor Yellow
    & $venvPip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

    Write-Host "[*] Instalando AnemoiaMIR con stack completo [audio-dl,dev]..." -ForegroundColor Yellow
    & $venvPip install -e ".[audio-dl,dev]"

    if (-not $SkipBeatThis) {
        Write-Host "[*] Instalando Beat This! (CPJKU SOTA beat/downbeat tracker)..." -ForegroundColor Yellow
        try {
            & $venvPip install "git+https://github.com/CPJKU/beat_this.git"
        } catch {
            Write-Warning "No se pudo instalar beat-this desde GitHub; el sistema usará fallback librosa automáticamente."
        }
    }
} else {
    Write-Host "[*] Instalando AnemoiaMIR en modo MVP ligero [dev]..." -ForegroundColor Yellow
    & $venvPip install -e ".[dev]"
}

# 5. Crear carpetas locales de datos para Plastic Love
New-Item -ItemType Directory -Force -Path "data\raw\plastic_love" | Out-Null
New-Item -ItemType Directory -Force -Path "data\raw\stay_with_me" | Out-Null
New-Item -ItemType Directory -Force -Path "data\cache_stems" | Out-Null
New-Item -ItemType Directory -Force -Path "models" | Out-Null
New-Item -ItemType Directory -Force -Path "outputs" | Out-Null

Write-Host ""
Write-Host "=== Ejecutando diagnóstico de hardware y dependencias ===" -ForegroundColor Cyan
& .\.venv\Scripts\anemoia-mir.exe doctor

Write-Host ""
Write-Host "[LISTO] Para activar el entorno en PowerShell ejecuta:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "[PRUEBA] Coloca original.wav y remix.wav en data\raw\plastic_love\ y corre:" -ForegroundColor Green
Write-Host "  anemoia-mir analyze --orig data\raw\plastic_love\original_plastic_love_1984.wav --remed data\raw\plastic_love\remix_vaporwave_01.wav --mode full --out outputs\plastic_love_vw01" -ForegroundColor White
