param(
    [ValidateSet("actkv-b16k", "legacy-b16k", "actkv-b32k", "legacy-b32k", "layerwise-b32k")]
    [string]$Preset = "actkv-b16k",
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8081,
    [int]$DiskCacheMiB = 0
)

$ErrorActionPreference = "Stop"
$WorkspaceRoot = Split-Path -Parent $PSScriptRoot
$Settings = Get-Content (Join-Path $WorkspaceRoot "local.settings.json") -Raw | ConvertFrom-Json

if ($Port -eq [int]$Settings.existing_service_port_do_not_touch) {
    throw "Port $Port is reserved for the existing protected service; choose a free port such as 8081."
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
& $ServerExe @CommonArgs @PresetArgs @DiskArgs 2>&1 | Tee-Object -FilePath $LogFile
