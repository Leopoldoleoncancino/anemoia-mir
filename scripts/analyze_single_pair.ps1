<#
.SYNOPSIS
    Analiza un par Original vs. Remix en Windows 11 + RTX 3060 y abre la carpeta de resultados.
.EXAMPLE
    .\scripts\analyze_single_pair.ps1 -Orig "data\raw\plastic_love\original.wav" -Remed "data\raw\plastic_love\remix_vw.wav" -PairId "plastic_love_vw01"
#>
param(
    [Parameter(Mandatory=$true)][string]$Orig,
    [Parameter(Mandatory=$true)][string]$Remed,
    [string]$PairId = "plastic_love_pair",
    [string]$Work = "Plastic Love",
    [string]$OrigArtist = "Mariya Takeuchi",
    [string]$RemedArtist = "Vaporwave Remediation",
    [ValidateSet("classic_vaporwave","mallsoft","future_funk","vaporwave")][string]$Subgenre = "classic_vaporwave",
    [ValidateSet("full","mvp")][string]$Mode = "full",
    [switch]$Mert
)

$ErrorActionPreference = "Stop"
$outDir = "outputs\$PairId"
$argsList = @(
    "analyze",
    "--orig", $Orig,
    "--remed", $Remed,
    "--pair-id", $PairId,
    "--work", $Work,
    "--orig-artist", $OrigArtist,
    "--remed-artist", $RemedArtist,
    "--subgenre", $Subgenre,
    "--mode", $Mode,
    "--out", $outDir,
    "-v"
)
if ($Mert) { $argsList += "--mert" }

& .\.venv\Scripts\anemoia-mir.exe @argsList
Write-Host "`n[OK] Resultados listos en $outDir" -ForegroundColor Green
Start-Process explorer.exe (Resolve-Path $outDir)
