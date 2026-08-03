param(
    [ValidateSet('auto', 'cpu', 'cu124')]
    [string]$TorchBackend = 'auto'
)

$ErrorActionPreference = 'Stop'

$runtimeRoot = Join-Path $env:USERPROFILE '.codex\runtimes\ai-vocal-isolation'
$venvPath = Join-Path $runtimeRoot '.venv'
$runtimePython = Join-Path $venvPath 'Scripts\python.exe'
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)

function Assert-NativeSuccess([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg is required. Install FFmpeg and ensure ffmpeg.exe is on PATH.'
}

if ($TorchBackend -eq 'auto') {
    $TorchBackend = 'cpu'
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $memoryText = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null |
            Select-Object -First 1
        $memoryMiB = 0
        if ([int]::TryParse(($memoryText -replace '[^0-9]', ''), [ref]$memoryMiB) -and $memoryMiB -ge 6144) {
            $TorchBackend = 'cu124'
        }
    }
}

New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
    if ($hasUv) {
        & uv venv --python 3.12 $venvPath
        Assert-NativeSuccess 'Virtual environment creation failed.'
    } else {
        & py -3.12 -m venv $venvPath
        Assert-NativeSuccess 'Virtual environment creation failed.'
    }
}

if ($TorchBackend -eq 'cu124') {
    $torchVersion = '2.6.0'
    $torchIndex = 'https://download.pytorch.org/whl/cu124'
} else {
    $torchVersion = '2.10.0'
    $torchIndex = 'https://download.pytorch.org/whl/cpu'
}

if ($hasUv) {
    & uv pip install --python $runtimePython "torch==$torchVersion" "torchaudio==$torchVersion" --index-url $torchIndex
    Assert-NativeSuccess 'PyTorch/Torchaudio installation failed.'
    & uv pip install --python $runtimePython numpy
    Assert-NativeSuccess 'NumPy installation failed.'
} else {
    & $runtimePython -m pip install "torch==$torchVersion" "torchaudio==$torchVersion" --index-url $torchIndex
    Assert-NativeSuccess 'PyTorch/Torchaudio installation failed.'
    & $runtimePython -m pip install numpy
    Assert-NativeSuccess 'NumPy installation failed.'
}

& $runtimePython -c @'
from pathlib import Path
import torch
import torchaudio

bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB
bundle.get_model()
checkpoint = Path(torch.hub.get_dir()) / 'torchaudio' / bundle._model_path
if not checkpoint.is_file():
    raise RuntimeError(f'Demucs checkpoint was not cached: {checkpoint}')
print(f'READY: torch={torch.__version__}, CUDA={torch.cuda.is_available()}')
print(f'MODEL_READY: {checkpoint} ({checkpoint.stat().st_size} bytes)')
'@
Assert-NativeSuccess 'Hybrid Demucs model download or cache validation failed.'
