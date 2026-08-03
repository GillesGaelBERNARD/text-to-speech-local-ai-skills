$engine = 'chatterbox'
for ($index = 0; $index -lt $args.Count; $index++) {
    if ($args[$index] -eq '--engine' -and $index + 1 -lt $args.Count) {
        $engine = $args[$index + 1].ToLowerInvariant()
        break
    }
    if ($args[$index] -like '--engine=*') {
        $engine = ($args[$index] -split '=', 2)[1].ToLowerInvariant()
        break
    }
}

switch ($engine) {
    'pocket' {
        $runtimePython = Join-Path $env:USERPROFILE '.codex\runtimes\local-voice-tts\pocket\.venv\Scripts\python.exe'
        $scriptPath = Join-Path $PSScriptRoot 'pocket_native.py'
    }
    'chatterbox' {
        $runtimePython = Join-Path $env:USERPROFILE '.codex\runtimes\chatterbox-turbo\.venv\Scripts\python.exe'
        $scriptPath = Join-Path $PSScriptRoot 'speak.py'
    }
    default {
        Write-Error "Unknown engine '$engine'. Choose pocket or chatterbox."
        exit 1
    }
}

if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
    Write-Error "$engine runtime not found. Run '$PSScriptRoot\setup.ps1' -Engine $engine first."
    exit 1
}

& $runtimePython $scriptPath @args
exit $LASTEXITCODE
