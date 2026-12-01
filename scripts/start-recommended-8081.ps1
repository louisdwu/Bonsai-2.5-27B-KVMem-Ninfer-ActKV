param(
    [ValidateSet("actkv-b16k", "legacy-b16k", "actkv-b32k", "legacy-b32k", "layerwise-b32k")]
    [string]$Preset = "actkv-b16k",
    [string]$ListenHost = "0.0.0.0",
    [int]$Port = 8081,
    [int]$DiskCacheMiB = 0
)

$ErrorActionPreference = "Stop"
$WorkspaceRoot = Split-Path -Parent $PSScriptRoot
$Settings = Get-Content (Join-Path $WorkspaceRoot "local.settings.json") -Raw | ConvertFrom-Json

if ($Port -eq [int]$Settings.existing_service_port_do_not_touch) {
    throw "Port $Port is reserved for the existing protected service; choose a free port such as 8081."
}

$portBusy = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient
    # Probe loopback: a listener on 0.0.0.0:Port also occupies 127.0.0.1:Port.
    $iar = $tcp.BeginConnect("127.0.0.1", $Port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(300, $false) -and $tcp.Connected) { $portBusy = $true }
    $tcp.Close()
} catch {}
if ($portBusy) {
    throw "Port ${ListenHost}:${Port} is already in use; stop the conflicting process or pass -Port with a free port."
}

$ServerExe = Join-Path $WorkspaceRoot "build\ninfer-sm75\portable\ninfer-serve.exe"
if (-not (Test-Path $ServerExe)) {
    throw "Engine binary not found at $ServerExe"
}

$ModelPath = $Settings.model_path
if (-not (Test-Path $ModelPath)) {
    throw "Read-only model artifact not found at $ModelPath"
}

$CommonArgs = @(
    $ModelPath,
    "--model-id", $Settings.model_id,
    "--host", $ListenHost,
    "--port", "$Port",
    "--max-context", "131072",
    "--rope-yarn",
    "--kv-dtype", "rk4v4",
    "--gdn-state-fp16",
    "--kvmem",
    "--kvmem-gen-reserve", "1024",
    "--kvmem-query-max-tokens", "512",
    "--kvmem-query-replay-max-tokens", "2048",
    "--prefill-chunk", "512",
    "--spec", "mtp",
    "--draft-tokens", "3",
    "--adaptive-mtp"
)

switch ($Preset) {
    "actkv-b16k" {
        $PresetArgs = @("--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384")
    }
    "legacy-b16k" {
        $PresetArgs = @("--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "16384")
    }
    "actkv-b32k" {
        $PresetArgs = @("--kvmem-actkv", "--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768")
    }
    "legacy-b32k" {
        $PresetArgs = @("--kvmem-recall-strategy", "legacy", "--kvmem-query-scorer", "page-softmax", "--kvmem-budget", "32768")
    }
    "layerwise-b32k" {
        $PresetArgs = @("--kvmem-recall-strategy", "layerwise", "--kvmem-budget", "32768")
    }
}

$DiskArgs = @()
if ($DiskCacheMiB -gt 0) {
    $DiskDir = Join-Path $WorkspaceRoot "cache\kvmem_disk"
    New-Item -ItemType Directory -Force -Path $DiskDir | Out-Null
    $DiskArgs = @("--kvmem-disk-path", $DiskDir, "--kvmem-disk-mib", "$DiskCacheMiB")
}

$LogDir = Join-Path $WorkspaceRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir ("serve-" + $Preset + "-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")

Write-Host "Starting $Preset on http://${ListenHost}:${Port} (log: $LogFile)"
$ErrorActionPreference = "Continue"
$writer = New-Object System.IO.StreamWriter($LogFile, $false, [System.Text.Encoding]::UTF8)
$writer.AutoFlush = $true
try {
    & $ServerExe @CommonArgs @PresetArgs @DiskArgs 2>&1 | ForEach-Object {
        $line = [string]$_
        Write-Host $line
        $writer.WriteLine($line)
    }
    $exitCode = $LASTEXITCODE
} finally {
    $writer.Dispose()
}
if ($exitCode -ne 0) {
    Write-Host "ninfer-serve exited with code $exitCode (see $LogFile)" -ForegroundColor Red
}
exit $exitCode
