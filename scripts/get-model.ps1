# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
#
# Download a model from Hugging Face and convert it to .nawat.
#
#   .\scripts\get-model.ps1                                   # Qwen2.5-0.5B-Instruct, q8
#   .\scripts\get-model.ps1 -Repo Qwen/Qwen2.5-0.5B-Instruct -Type q4
#   .\scripts\get-model.ps1 -Repo HuggingFaceTB/SmolLM2-135M-Instruct
#
# Needs Python 3 with numpy. Files go to models\<name>\.

param(
    [string]$Repo = "Qwen/Qwen2.5-0.5B-Instruct",
    [ValidateSet("f32", "q8", "q4")]
    [string]$Type = "q8"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is much faster without the progress bar

$Name = Split-Path $Repo -Leaf
$Root = Split-Path $PSScriptRoot -Parent
$Dir = Join-Path $Root "models\$Name"
$Out = Join-Path $Root ("models\" + $Name.ToLower() + "-$Type.nawat")
$Base = "https://huggingface.co/$Repo/resolve/main"

New-Item -ItemType Directory -Force -Path $Dir | Out-Null
foreach ($f in @("config.json", "tokenizer.json", "generation_config.json", "model.safetensors")) {
    $dest = Join-Path $Dir $f
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 0)) {
        Write-Host "have     $f"
        continue
    }
    Write-Host "download $f"
    try {
        Invoke-WebRequest -Uri "$Base/$f" -OutFile "$dest.part" -UseBasicParsing
        Move-Item -Force "$dest.part" $dest
    } catch {
        Remove-Item -ErrorAction SilentlyContinue "$dest.part"
        if ($f -eq "generation_config.json") { continue }
        Write-Error "could not download $Base/$f (sharded model-0000x-of-0000y.safetensors files are not handled by this script)"
    }
}

$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $py -c "import numpy"
if ($LASTEXITCODE -ne 0) { Write-Error "numpy is required (pip install numpy)" }
& $py (Join-Path $Root "tools\convert.py") $Dir -o $Out -t $Type
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ""
Write-Host "ready: $Out"
Write-Host "try:   .\build\nawat.exe chat `"$Out`""
