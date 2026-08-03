param(
    [Parameter(Mandatory = $true)]
    [string]$ControllerPython,

    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$runtimeRoot = Join-Path $env:USERPROFILE '.codex\runtimes\pocket-tts-native'
$pocketScript = Join-Path $PSScriptRoot 'pocket_native.py'
$sourcePatch = Join-Path $PSScriptRoot 'pockettts-cpp-2.1.patch'
$assetResolver = Join-Path $PSScriptRoot 'resolve_pocket_assets.py'
$defaultReference = Join-Path (Split-Path $PSScriptRoot -Parent) 'assets\emily_pocket_reference.mp3'
$sourceCommit = 'e801e7d6c2692121a39e80ae525cb5265174a495'
$sourceUrl = 'https://github.com/VolgaGerm/PocketTTS.cpp.git'
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)

function Assert-NativeSuccess([string]$Message) {
    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

foreach ($command in @('git', 'cmake', 'ffmpeg')) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "Optimized Pocket setup requires '$command' on PATH."
    }
}
foreach ($file in @($ControllerPython, $pocketScript, $sourcePatch, $assetResolver, $defaultReference)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Pocket setup file is missing: $file"
    }
}

if (-not $Force -and (Test-Path -LiteralPath (Join-Path $runtimeRoot 'pocket-tts.exe') -PathType Leaf)) {
    & $ControllerPython $pocketScript --engine pocket --check
    if ($LASTEXITCODE -eq 0) {
        $probe = Join-Path $env:TEMP "pocket-native-reuse-$([guid]::NewGuid().ToString('N')).wav"
        try {
            & $ControllerPython $pocketScript --engine pocket --text 'Pocket runtime ready.' --output $probe
            Assert-NativeSuccess 'Existing optimized Pocket runtime failed its audio smoke test.'
        } finally {
            if (Test-Path -LiteralPath $probe) {
                Remove-Item -LiteralPath $probe -Force
            }
        }
        Write-Host "Reusing shared optimized Pocket runtime: $runtimeRoot"
        return
    }
    Write-Host 'Existing Pocket runtime did not validate; rebuilding it atomically.'
}

$tempBase = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$tempRoot = Join-Path $tempBase ("pocket-native-setup-" + [guid]::NewGuid().ToString('N'))
$sourceRoot = Join-Path $tempRoot 'PocketTTS.cpp'
$buildRoot = Join-Path $sourceRoot '.build'
$exportVenv = Join-Path $tempRoot 'export-venv'
$exportPython = Join-Path $exportVenv 'Scripts\python.exe'
$exportedModels = Join-Path $tempRoot 'models-exported'
$stageRoot = Join-Path $tempRoot 'runtime-stage'
$stageModels = Join-Path $stageRoot 'models'
$stageVoices = Join-Path $stageRoot 'voices'
$savedCL = $env:CL
$savedPythonPath = $env:PYTHONPATH
$savedPythonHome = $env:PYTHONHOME
$savedPythonUtf8 = $env:PYTHONUTF8

New-Item -ItemType Directory -Force -Path $tempRoot, $stageModels, $stageVoices | Out-Null
try {
    & git clone --quiet $sourceUrl $sourceRoot
    Assert-NativeSuccess 'PocketTTS.cpp clone failed.'
    & git -C $sourceRoot checkout --quiet --detach $sourceCommit
    Assert-NativeSuccess "PocketTTS.cpp checkout failed for $sourceCommit."
    & git -C $sourceRoot apply $sourcePatch
    Assert-NativeSuccess 'PocketTTS.cpp compatibility patch failed.'

    if ($hasUv) {
        & uv venv --python 3.12 $exportVenv
    } else {
        & py -3.12 -m venv $exportVenv
    }
    Assert-NativeSuccess 'Pocket export environment creation failed.'

    if ($hasUv) {
        & uv pip install --python $exportPython torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
        Assert-NativeSuccess 'Pocket export PyTorch installation failed.'
        & uv pip install --python $exportPython pocket-tts==2.1.0 onnx==1.19.1 onnxruntime==1.23.2 onnxscript
    } else {
        & $exportPython -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cpu
        Assert-NativeSuccess 'Pocket export PyTorch installation failed.'
        & $exportPython -m pip install pocket-tts==2.1.0 onnx==1.19.1 onnxruntime==1.23.2 onnxscript
    }
    Assert-NativeSuccess 'Pocket export dependencies installation failed.'

    $env:PYTHONPATH = $null
    $env:PYTHONHOME = $null
    $env:PYTHONUTF8 = '1'
    $assetJson = (& $exportPython $assetResolver | Select-Object -Last 1)
    Assert-NativeSuccess 'Official Kyutai asset resolution failed. Accept the model terms and authenticate with Hugging Face if prompted.'
    $assets = $assetJson | ConvertFrom-Json
    if (-not (Test-Path -LiteralPath $assets.weights -PathType Leaf) -or
        -not (Test-Path -LiteralPath $assets.tokenizer -PathType Leaf)) {
        throw 'Official Kyutai Pocket assets were not resolved to local files.'
    }

    & $exportPython (Join-Path $sourceRoot 'export_onnx.py') `
        --output-dir $exportedModels `
        --weights $assets.weights `
        --tokenizer-source $assets.tokenizer
    Assert-NativeSuccess 'Pocket ONNX export, INT8 quantization, or validation failed.'

    Remove-Item Env:CL -ErrorAction SilentlyContinue
    $configure = @('-S', $sourceRoot, '-B', $buildRoot, '-G', 'Visual Studio 17 2022', '-A', 'x64')
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $vsInstance = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
        if ($vsInstance) {
            $configure += "-DCMAKE_GENERATOR_INSTANCE=$vsInstance"
        }
    }
    & cmake @configure
    Assert-NativeSuccess 'Pocket CMake configuration failed. Install Visual Studio 2022 C++ Build Tools.'
    & cmake --build $buildRoot --config Release --parallel 8
    Assert-NativeSuccess 'Pocket native Release build failed.'

    Copy-Item -LiteralPath (Join-Path $sourceRoot 'Release\pocket-tts.exe') -Destination $stageRoot
    Copy-Item -LiteralPath (Join-Path $sourceRoot 'Release\onnxruntime.dll') -Destination $stageRoot
    foreach ($name in @(
        'mimi_encoder.onnx',
        'text_conditioner.onnx',
        'flow_lm_main_int8.onnx',
        'flow_lm_flow_int8.onnx',
        'mimi_decoder_int8.onnx',
        'tokenizer.model'
    )) {
        Copy-Item -LiteralPath (Join-Path $exportedModels $name) -Destination $stageModels
    }

    # Preserve valid content-addressed voices when rebuilding the same pinned runtime.
    $oldVoices = Join-Path $runtimeRoot 'voices'
    if (Test-Path -LiteralPath $oldVoices -PathType Container) {
        Get-ChildItem -LiteralPath $oldVoices -Force | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $stageVoices -Recurse -Force
        }
    }

    $probe = Join-Path $tempRoot 'pocket-native-setup-check.wav'
    & (Join-Path $stageRoot 'pocket-tts.exe') `
        --precision int8 --threads 8 --seed 593 --lsd-steps 2 `
        --models-dir $stageModels --tokenizer (Join-Path $stageModels 'tokenizer.model') `
        --voices-dir $stageVoices 'Pocket runtime ready.' $defaultReference $probe
    Assert-NativeSuccess 'Pocket native end-to-end smoke test failed.'
    if (-not (Test-Path -LiteralPath $probe -PathType Leaf) -or (Get-Item -LiteralPath $probe).Length -le 44) {
        throw 'Pocket native smoke test did not produce audio.'
    }

    $backupRoot = "$runtimeRoot.backup-$([guid]::NewGuid().ToString('N'))"
    $hadRuntime = Test-Path -LiteralPath $runtimeRoot
    try {
        if ($hadRuntime) {
            Move-Item -LiteralPath $runtimeRoot -Destination $backupRoot
        }
        Move-Item -LiteralPath $stageRoot -Destination $runtimeRoot
    } catch {
        if (-not (Test-Path -LiteralPath $runtimeRoot) -and (Test-Path -LiteralPath $backupRoot)) {
            Move-Item -LiteralPath $backupRoot -Destination $runtimeRoot
        }
        throw
    }
    if (Test-Path -LiteralPath $backupRoot) {
        Remove-Item -LiteralPath $backupRoot -Recurse -Force
    }

    & $ControllerPython $pocketScript --engine pocket --check
    Assert-NativeSuccess 'Optimized Pocket runtime validation failed after deployment.'
} finally {
    $env:CL = $savedCL
    $env:PYTHONPATH = $savedPythonPath
    $env:PYTHONHOME = $savedPythonHome
    $env:PYTHONUTF8 = $savedPythonUtf8
    $resolvedTemp = [IO.Path]::GetFullPath($tempRoot)
    $tempPrefix = $tempBase.TrimEnd('\') + '\'
    if ((Test-Path -LiteralPath $resolvedTemp) -and
        $resolvedTemp.StartsWith($tempPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $resolvedTemp -Recurse -Force
    }
}
