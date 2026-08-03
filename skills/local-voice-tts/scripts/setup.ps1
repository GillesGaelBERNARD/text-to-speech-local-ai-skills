param(
    [ValidateSet('pocket', 'chatterbox', 'all')]
    [string]$Engine = 'all',

    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$ChatterboxBackend = 'auto',

    [ValidateSet('q8', 'q4')]
    [string]$ChatterboxQuant = 'q8',

    [switch]$InstallVoiceBaker,

    [switch]$ForcePocketRebuild
)

$ErrorActionPreference = 'Stop'
$speakScript = Join-Path $PSScriptRoot 'speak.py'
$skillRoot = Split-Path $PSScriptRoot -Parent
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
$runtimeRoot = Join-Path $env:USERPROFILE '.codex\runtimes\local-voice-tts'
$chatterboxRoot = Join-Path $env:USERPROFILE '.codex\runtimes\chatterbox-turbo'

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw 'FFmpeg is required. Install FFmpeg and ensure ffmpeg.exe is on PATH.'
}

function Assert-NativeSuccess([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

function New-PythonEnvironment([string]$PythonVersion, [string]$VenvPath) {
    $runtimePython = Join-Path $VenvPath 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path $VenvPath -Parent) | Out-Null
        if ($hasUv) {
            & uv venv --python $PythonVersion $VenvPath | Out-Host
        } else {
            & py "-$PythonVersion" -m venv $VenvPath | Out-Host
        }
        Assert-NativeSuccess "Python $PythonVersion virtual environment creation failed."
    }
    return $runtimePython
}

function Install-Pocket {
    $pocketRoot = Join-Path $runtimeRoot 'pocket'
    $runtimePython = New-PythonEnvironment '3.12' (Join-Path $pocketRoot '.venv')
    & (Join-Path $PSScriptRoot 'setup-pocket-native.ps1') `
        -ControllerPython $runtimePython `
        -Force:$ForcePocketRebuild
    Assert-NativeSuccess 'Optimized native Pocket setup failed.'
}

function Resolve-ChatterboxBackend {
    if ($ChatterboxBackend -ne 'auto') {
        return $ChatterboxBackend
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        return 'cuda'
    }
    return 'cpu'
}

function Install-CrispRuntime([string]$SelectedBackend) {
    $release = 'v0.8.25'
    $crispRoot = Join-Path $chatterboxRoot 'crispasr'
    $crispExe = Join-Path $crispRoot 'crispasr.exe'
    if (Test-Path -LiteralPath $crispExe -PathType Leaf) {
        $installedVersion = (& $crispExe --version 2>&1 | Out-String)
        $hasRequestedBackend = $SelectedBackend -ne 'cuda' -or $installedVersion -match 'cuda'
        if ($installedVersion -match '0\.8\.25' -and $hasRequestedBackend) {
            return $crispExe
        }
        Write-Host "Updating incompatible CrispASR runtime at $crispRoot"
    }

    $asset = if ($SelectedBackend -eq 'cuda') {
        'crispasr-windows-x86_64-cuda.zip'
    } else {
        'crispasr-windows-x86_64-cpu.zip'
    }
    $expectedSha256 = if ($SelectedBackend -eq 'cuda') {
        '964890a77147365f92ad41e358889026db8b31fbc839c039a13a97f271c8b861'
    } else {
        '07c668ecfa2942f6d6d4bfc82429a84d35824a7419a796d03fae6f15a3ce8d45'
    }
    $temporary = Join-Path $env:TEMP "local-voice-crisp-$([guid]::NewGuid().ToString('N'))"
    $archive = Join-Path $temporary $asset
    $extract = Join-Path $temporary 'extract'
    try {
        New-Item -ItemType Directory -Force -Path $temporary, $extract | Out-Null
        $url = "https://github.com/CrispStrobe/CrispASR/releases/download/$release/$asset"
        Invoke-WebRequest -Uri $url -OutFile $archive
        $actualSha256 = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualSha256 -ne $expectedSha256) {
            throw "CrispASR archive checksum mismatch. Expected $expectedSha256, got $actualSha256."
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $extract -Force
        $downloadedExe = Get-ChildItem -LiteralPath $extract -Recurse -Filter 'crispasr.exe' | Select-Object -First 1
        if (-not $downloadedExe) {
            throw 'Downloaded CrispASR archive did not contain crispasr.exe.'
        }
        New-Item -ItemType Directory -Force -Path $crispRoot | Out-Null
        Copy-Item -Path (Join-Path $downloadedExe.Directory.FullName '*') -Destination $crispRoot -Recurse -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Recurse -Force
        }
    }
    return $crispExe
}

function Install-Q4Models([string]$CacheRoot) {
    New-Item -ItemType Directory -Force -Path $CacheRoot | Out-Null
    $baseUrl = 'https://huggingface.co/cstr/chatterbox-turbo-GGUF/resolve/main'
    foreach ($name in @('chatterbox-turbo-t3-q4_k.gguf', 'chatterbox-turbo-s3gen-q4_k.gguf')) {
        $destination = Join-Path $CacheRoot $name
        if (-not (Test-Path -LiteralPath $destination -PathType Leaf)) {
            $partial = "$destination.partial-$([guid]::NewGuid().ToString('N'))"
            try {
                Invoke-WebRequest -Uri "$baseUrl/$name" -OutFile $partial
                if ((Get-Item -LiteralPath $partial).Length -lt 100MB) {
                    throw "Downloaded Q4 model is unexpectedly small: $name"
                }
                Move-Item -LiteralPath $partial -Destination $destination -Force
            } finally {
                if (Test-Path -LiteralPath $partial) {
                    Remove-Item -LiteralPath $partial -Force
                }
            }
        }
    }
}

function Install-VoiceBaker([string]$SelectedBackend) {
    $sharedPython = Join-Path $chatterboxRoot '.venv\Scripts\python.exe'
    $sharedPackages = Join-Path $chatterboxRoot '.venv\Lib\site-packages'
    if (
        (Test-Path -LiteralPath $sharedPython -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $sharedPackages 'chatterbox') -PathType Container) -and
        (Test-Path -LiteralPath (Join-Path $sharedPackages 'gguf') -PathType Container)
    ) {
        & $sharedPython -c "import chatterbox, gguf, torch; print('Reusing compatible voice baker; CUDA:', torch.cuda.is_available())"
        Assert-NativeSuccess 'Shared Chatterbox voice-baker import validation failed.'
        return
    }
    $bakerRoot = Join-Path $chatterboxRoot 'voice-baker'
    $runtimePython = New-PythonEnvironment '3.11' (Join-Path $bakerRoot '.venv')
    $torchIndex = if ($SelectedBackend -eq 'cuda') {
        'https://download.pytorch.org/whl/cu124'
    } else {
        'https://download.pytorch.org/whl/cpu'
    }
    if ($hasUv) {
        & uv pip install --python $runtimePython torch==2.6.0 torchaudio==2.6.0 --index-url $torchIndex
        Assert-NativeSuccess 'Chatterbox voice-baker PyTorch installation failed.'
        & uv pip install --python $runtimePython chatterbox-tts==0.1.7 gguf==0.19.0 numpy==1.26.4 setuptools==80.9.0
    } else {
        & $runtimePython -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url $torchIndex
        Assert-NativeSuccess 'Chatterbox voice-baker PyTorch installation failed.'
        & $runtimePython -m pip install chatterbox-tts==0.1.7 gguf==0.19.0 numpy==1.26.4 setuptools==80.9.0
    }
    Assert-NativeSuccess 'Chatterbox voice-baker installation failed.'
    & $runtimePython -c "import chatterbox, gguf, torch; print('Voice baker ready; CUDA:', torch.cuda.is_available())"
    Assert-NativeSuccess 'Chatterbox voice-baker import validation failed.'
}

function Install-Chatterbox {
    $selectedBackend = Resolve-ChatterboxBackend
    $controllerPython = New-PythonEnvironment '3.11' (Join-Path $chatterboxRoot '.venv')
    $crispExe = Install-CrispRuntime $selectedBackend
    $voicePack = Join-Path $skillRoot 'assets\emily_chatterbox_voice.gguf'
    if (-not (Test-Path -LiteralPath $voicePack -PathType Leaf)) {
        throw "Bundled CC0 Emily Chatterbox voice pack is missing: $voicePack"
    }
    $voicePackSha256 = (Get-FileHash -LiteralPath $voicePack -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($voicePackSha256 -ne '56f6d044aee7ac7af184c24d56a6e5d9a9052f9d0907f843bbdd733d7f05882a') {
        throw "Bundled CC0 Emily voice-pack checksum mismatch: $voicePack"
    }
    if ($selectedBackend -eq 'cuda') {
        & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
        Assert-NativeSuccess 'NVIDIA driver validation failed.'
    }

    $cacheRoot = if ($env:CRISPASR_CACHE_DIR) {
        [System.IO.Path]::GetFullPath($env:CRISPASR_CACHE_DIR)
    } else {
        Join-Path $env:USERPROFILE '.cache\crispasr'
    }
    if ($ChatterboxQuant -eq 'q4') {
        Install-Q4Models $cacheRoot
    }

    $probe = Join-Path $env:TEMP "local-voice-chatterbox-check-$([guid]::NewGuid().ToString('N')).wav"
    try {
        if ($ChatterboxQuant -eq 'q8') {
            & $crispExe --backend chatterbox-turbo -m auto --voice $voicePack --i-have-rights `
                --no-spoken-disclaimer --accept-marking-responsibility --seed 593 `
                --tts 'Chatterbox runtime ready.' --tts-output $probe
        } else {
            & $crispExe --backend chatterbox-turbo `
                -m (Join-Path $cacheRoot 'chatterbox-turbo-t3-q4_k.gguf') `
                --codec-model (Join-Path $cacheRoot 'chatterbox-turbo-s3gen-q4_k.gguf') `
                --voice $voicePack --i-have-rights --no-spoken-disclaimer `
                --accept-marking-responsibility --seed 593 `
                --tts 'Chatterbox runtime ready.' --tts-output $probe
        }
        Assert-NativeSuccess "Native Chatterbox $ChatterboxQuant model download or validation failed."
    } finally {
        if (Test-Path -LiteralPath $probe) {
            Remove-Item -LiteralPath $probe -Force
        }
    }

    if ($InstallVoiceBaker) {
        Install-VoiceBaker $selectedBackend
    }
    & $controllerPython $speakScript --engine chatterbox --quant $ChatterboxQuant --check
    Assert-NativeSuccess 'Native Chatterbox Turbo offline validation failed.'
}

if ($Engine -in @('pocket', 'all')) {
    Install-Pocket
}
if ($Engine -in @('chatterbox', 'all')) {
    Install-Chatterbox
}
