param(
    [Parameter(Mandatory = $true)]
    [string]$Reference,

    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,

    [string]$Name,

    [ValidateSet('pocket', 'chatterbox', 'all')]
    [string]$Engine = 'all',

    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Device = 'auto',

    [switch]$ConfirmVoiceRights,

    [switch]$Force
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
    $pocketState = Join-Path $outputPath "$safeName.pocket.json"
    $pocketArguments = @('--engine', 'pocket', '--prepare-voice', '--reference', $referencePath, '--voice-state', $pocketState, '--confirm-voice-rights')
    if ($Force) { $pocketArguments += '--force' }
    & $speakScript @pocketArguments
    if ($LASTEXITCODE -ne 0) {
        throw 'Pocket voice-state preparation failed.'
    }
    Write-Host "POCKET_VOICE_READY: $pocketState"
}

if ($Engine -in @('chatterbox', 'all')) {
    $bakerPython = Join-Path $env:USERPROFILE '.codex\runtimes\chatterbox-turbo\voice-baker\.venv\Scripts\python.exe'
    $sharedBakerPython = Join-Path $env:USERPROFILE '.codex\runtimes\chatterbox-turbo\.venv\Scripts\python.exe'
    $sharedPackages = Join-Path $env:USERPROFILE '.codex\runtimes\chatterbox-turbo\.venv\Lib\site-packages'
    $hasCompatibleSharedBaker = (
        (Test-Path -LiteralPath $sharedBakerPython -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $sharedPackages 'chatterbox') -PathType Container) -and
        (Test-Path -LiteralPath (Join-Path $sharedPackages 'gguf') -PathType Container)
    )
    if (-not (Test-Path -LiteralPath $bakerPython -PathType Leaf) -and -not $hasCompatibleSharedBaker) {
        Write-Host 'Installing the one-time Chatterbox voice baker...'
        & (Join-Path $PSScriptRoot 'setup.ps1') -Engine chatterbox -ChatterboxBackend $Device -InstallVoiceBaker
        if ($LASTEXITCODE -ne 0) {
            throw 'Chatterbox voice-baker setup failed.'
        }
    }
    $chatterboxState = Join-Path $outputPath "$safeName.chatterbox.gguf"
    $chatterboxArguments = @('--engine', 'chatterbox', '--prepare-voice', '--reference', $referencePath, '--voice-state', $chatterboxState, '--device', $Device, '--confirm-voice-rights')
    if ($Force) { $chatterboxArguments += '--force' }
    & $speakScript @chatterboxArguments
    if ($LASTEXITCODE -ne 0) {
        throw 'Chatterbox conditioning-state preparation failed.'
    }
    Write-Host "CHATTERBOX_VOICE_READY: $chatterboxState"
}
