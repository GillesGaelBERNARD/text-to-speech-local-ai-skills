$runtimePython = Join-Path $env:USERPROFILE '.codex\runtimes\ai-vocal-isolation\.venv\Scripts\python.exe'
$scriptPath = Join-Path $PSScriptRoot 'isolate_vocals.py'

if (-not (Test-Path -LiteralPath $runtimePython -PathType Leaf)) {
    Write-Error "Shared audio runtime not found. Run '$PSScriptRoot\setup.ps1' first."
    exit 1
}

& $runtimePython $scriptPath @args
exit $LASTEXITCODE
