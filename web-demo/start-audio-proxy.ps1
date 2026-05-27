[CmdletBinding()]
param(
    [int]$Port = 4180
)

$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:SMART_SPEAKER_PORT = "$Port"

Write-Host "Starting Gemini Live WebSocket smart speaker demo server..."
Write-Host "Browser TTS pipeline is disabled. The page connects directly to Gemini Live."
Write-Host "Open http://localhost:$Port/ after the server starts."

python (Join-Path $ScriptRoot "smart_speaker_backend.py")
