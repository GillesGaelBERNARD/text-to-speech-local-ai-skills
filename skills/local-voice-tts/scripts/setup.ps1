param(
    [ValidateSet('pocket', 'chatterbox', 'all')]
    [string]$Engine = 'all',

    [ValidateSet('auto', 'cpu', 'cu124')]
    [string]$ChatterboxBackend = 'auto'
)

$ErrorActionPreference = 'Stop'

$speakScript = Join-Path $PSScriptRoot 'speak.py'
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg is required. Install FFmpeg and ensure ffmpeg.exe is on PATH.'
}

function Assert-NativeSuccess([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

function Install-Pocket {
    $runtimeRoot = Join-Path $env:USERPROFILE '.codex\runtimes\local-voice-tts\pocket'
    $venvPath = Join-Path $runtimeRoot '.venv'
    $runtimePython = Join-Path $venvPath 'Scripts\python.exe'

    New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
    if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
        if ($hasUv) {
            & uv venv --python 3.12 $venvPath
            Assert-NativeSuccess 'Pocket TTS virtual environment creation failed.'
        } else {
            & py -3.12 -m venv $venvPath
            Assert-NativeSuccess 'Pocket TTS virtual environment creation failed.'
        }
    }

    if ($hasUv) {
        & uv pip install --python $runtimePython torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
        Assert-NativeSuccess 'Pocket TTS CPU PyTorch installation failed.'
        & uv pip install --python $runtimePython pocket-tts==2.1.0 soundfile
        Assert-NativeSuccess 'Pocket TTS installation failed.'
    } else {
        & $runtimePython -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
        Assert-NativeSuccess 'Pocket TTS CPU PyTorch installation failed.'
        & $runtimePython -m pip install pocket-tts==2.1.0 soundfile
        Assert-NativeSuccess 'Pocket TTS installation failed.'
    }

    & $runtimePython $speakScript --engine pocket --check --allow-download
    Assert-NativeSuccess 'Pocket TTS model download failed.'

    & $runtimePython $speakScript --engine pocket --check
    Assert-NativeSuccess 'Pocket TTS offline model validation failed.'
}

function Install-Chatterbox {
    $selectedBackend = $ChatterboxBackend
    if ($selectedBackend -eq 'auto') {
        $selectedBackend = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
            'cu124'
        } else {
            'cpu'
        }
    }

    $runtimeRoot = Join-Path $env:USERPROFILE '.codex\runtimes\local-voice-tts\chatterbox'
    $venvPath = Join-Path $runtimeRoot '.venv'
    $runtimePython = Join-Path $venvPath 'Scripts\python.exe'

    New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
    if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
        if ($hasUv) {
            & uv venv --python 3.11 $venvPath
            Assert-NativeSuccess 'Chatterbox Turbo virtual environment creation failed.'
        } else {
            & py -3.11 -m venv $venvPath
            Assert-NativeSuccess 'Chatterbox Turbo virtual environment creation failed.'
        }
    }

    $torchIndex = if ($selectedBackend -eq 'cu124') {
        'https://download.pytorch.org/whl/cu124'
    } else {
        'https://download.pytorch.org/whl/cpu'
    }
    $device = if ($selectedBackend -eq 'cu124') { 'cuda' } else { 'cpu' }

    if ($hasUv) {
        & uv pip install --python $runtimePython torch==2.6.0 torchaudio==2.6.0 --index-url $torchIndex
        Assert-NativeSuccess 'Chatterbox Turbo PyTorch installation failed.'
        & uv pip install --python $runtimePython chatterbox-tts==0.1.7 setuptools==80.9.0
        Assert-NativeSuccess 'Chatterbox Turbo installation failed.'
    } else {
        & $runtimePython -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url $torchIndex
        Assert-NativeSuccess 'Chatterbox Turbo PyTorch installation failed.'
        & $runtimePython -m pip install chatterbox-tts==0.1.7 setuptools==80.9.0
        Assert-NativeSuccess 'Chatterbox Turbo installation failed.'
    }

    if ($device -eq 'cuda') {
        & $runtimePython -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
        Assert-NativeSuccess 'Chatterbox Turbo cannot access the NVIDIA GPU. Retry with -ChatterboxBackend cpu or update the NVIDIA driver.'
    }

    $env:HF_HUB_DISABLE_XET = '1'
    & $runtimePython $speakScript --engine chatterbox --device $device --check --allow-download
    Assert-NativeSuccess 'Chatterbox Turbo model download failed.'

    & $runtimePython $speakScript --engine chatterbox --device $device --check
    Assert-NativeSuccess 'Chatterbox Turbo offline model validation failed.'
}

if ($Engine -in @('pocket', 'all')) {
    Install-Pocket
}
if ($Engine -in @('chatterbox', 'all')) {
    Install-Chatterbox
}
