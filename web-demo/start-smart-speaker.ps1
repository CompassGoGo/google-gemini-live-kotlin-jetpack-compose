[CmdletBinding()]
param(
    [int]$Port = 4180
)

& (Join-Path $PSScriptRoot "start-audio-proxy.ps1") -Port $Port
