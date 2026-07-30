param(
    [Parameter(Mandatory = $true)]
    [string]$Reference,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,

    [string]$Name,

    [ValidateSet('pocket', 'chatterbox', 'all')]
    [string]$Engine = 'all',

    [switch]$ConfirmVoiceRights
)

$ErrorActionPreference = 'Stop'

if (-not $ConfirmVoiceRights) {
    throw 'Voice preparation requires -ConfirmVoiceRights. Only clone voices with explicit lawful permission.'
}

$referencePath = [System.IO.Path]::GetFullPath((Resolve-Path -LiteralPath $Reference).Path)
if (-not (Test-Path -LiteralPath $referencePath -PathType Leaf)) {
    throw "Reference audio does not exist: $referencePath"
}

$outputPath = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $outputPath | Out-Null

if (-not $Name) {
    $Name = [System.IO.Path]::GetFileNameWithoutExtension($referencePath)
}
$safeName = $Name -replace '[^A-Za-z0-9._-]', '_'
if (-not $safeName) {
    throw 'The resulting voice name is empty.'
}

$speakScript = Join-Path $PSScriptRoot 'speak.ps1'

if ($Engine -in @('pocket', 'all')) {
    $pocketState = Join-Path $outputPath "$safeName.pocket.safetensors"
    & $speakScript --engine pocket --prepare-voice --reference $referencePath --voice-state $pocketState --confirm-voice-rights
    if ($LASTEXITCODE -ne 0) {
        throw 'Pocket voice-state preparation failed.'
    }
    Write-Host "POCKET_VOICE_READY: $pocketState"
}

if ($Engine -in @('chatterbox', 'all')) {
    $chatterboxState = Join-Path $outputPath "$safeName.chatterbox.pt"
    & $speakScript --engine chatterbox --prepare-voice --reference $referencePath --voice-state $chatterboxState --confirm-voice-rights
    if ($LASTEXITCODE -ne 0) {
        throw 'Chatterbox conditioning-state preparation failed.'
    }
    Write-Host "CHATTERBOX_VOICE_READY: $chatterboxState"
}
