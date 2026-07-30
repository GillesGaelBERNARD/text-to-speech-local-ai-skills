param(
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

$sourceRoot = Join-Path $PSScriptRoot 'skills'
$destinationRoot = Join-Path $env:USERPROFILE '.codex\skills'
$skillNames = @('local-voice-tts', 'ai-vocal-isolation')

New-Item -ItemType Directory -Force -Path $destinationRoot | Out-Null

foreach ($skillName in $skillNames) {
    $source = Join-Path $sourceRoot $skillName
    $destination = Join-Path $destinationRoot $skillName
    if (-not (Test-Path -LiteralPath $source -PathType Container)) {
        throw "Skill source is missing: $source"
    }
    if (Test-Path -LiteralPath $destination) {
        if (-not $Force) {
            throw "Skill already exists: $destination. Re-run with -Force to replace it."
        }
        Remove-Item -LiteralPath $destination -Recurse -Force
    }
    Copy-Item -LiteralPath $source -Destination $destination -Recurse
    Write-Host "Installed: $destination"
}

Write-Host 'Restart Codex to discover the installed skills.'
