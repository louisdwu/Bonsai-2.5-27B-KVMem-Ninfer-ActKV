# Isolated G1 Windows sm_75 configure & build script for Bonsai-2.5-27B-KVMem-Ninfer-ActKV.
# Never writes outside this workspace. Requires VS 2022 (>=17.14, MSVC >=19.44),
# CUDA Toolkit (>=12.8), and vcpkg triplet tree (ffmpeg + curl).
param(
    [ValidateSet("check", "configure", "build", "all")]
    [string]$Action = "check",
    [string]$CudaPath = $env:CUDA_PATH,
    [string]$VcpkgTree = $env:NINFER_VCPKG_TREE,
    [string]$BuildDir = "build\ninfer-sm75",
    [string]$CudaArch = "75",
    [int]$Parallel = 4
)

$ErrorActionPreference = "Stop"
$WorkspaceRoot = Split-Path -Parent $PSScriptRoot
$NinferSource = Join-Path $WorkspaceRoot "sources\ninfer"
$KvmemSource = Join-Path $WorkspaceRoot "sources\kvmem\kvmem"
$FullBuildDir = Join-Path $WorkspaceRoot $BuildDir
$EngineOutDir = Join-Path $WorkspaceRoot "engine"

function Find-VsVars64 {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($path in $candidates) {
        if (Test-Path $path) { return $path }
    }
    return $null
}

function Find-CudaPath {
    param([string]$Requested)
    if ($Requested -and (Test-Path (Join-Path $Requested "bin\nvcc.exe"))) { return $Requested }
    $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $versions = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending
        foreach ($dir in $versions) {
            if (Test-Path (Join-Path $dir.FullName "bin\nvcc.exe")) { return $dir.FullName }
        }
    }
    return $null
}

function Find-VcpkgTree {
    param([string]$Requested)
    if ($Requested -and (Test-Path (Join-Path $Requested "include\libavformat\avformat.h"))) { return $Requested }
    $candidates = @(
        (Join-Path $WorkspaceRoot "tools\vcpkg\installed\x64-windows"),
        (Join-Path $WorkspaceRoot "tools\vcpkg_installed\x64-windows"),
        "C:\vcpkg\installed\x64-windows"
    )
    if ($env:VCPKG_ROOT) {
        $candidates += (Join-Path $env:VCPKG_ROOT "installed\x64-windows")
    }
    foreach ($path in $candidates) {
        if (Test-Path (Join-Path $path "include\libavformat\avformat.h")) { return $path }
    }
    return $null
}

$vcvars = Find-VsVars64
$resolvedCuda = Find-CudaPath -Requested $CudaPath
$resolvedVcpkg = Find-VcpkgTree -Requested $VcpkgTree
$cmakeExe = Join-Path $WorkspaceRoot "tools\python\cmake\data\bin\cmake.exe"
if (-not (Test-Path $cmakeExe)) { $cmakeExe = (Get-Command cmake -ErrorAction SilentlyContinue).Source }
$ninjaExe = Join-Path $WorkspaceRoot "tools\python\bin\ninja.exe"
if (-not (Test-Path $ninjaExe)) { $ninjaExe = (Get-Command ninja -ErrorAction SilentlyContinue).Source }

Write-Output "=== G1 Toolchain Check ==="
Write-Output "Workspace : $WorkspaceRoot"
Write-Output "KVMem Dir : $KvmemSource"
Write-Output "vcvars64  : $(if ($vcvars) { $vcvars } else { 'MISSING (requires VS 2022 >= 17.14 / MSVC >= 19.44)' })"
Write-Output "CUDA Path : $(if ($resolvedCuda) { $resolvedCuda } else { 'MISSING (requires CUDA >= 12.8)' })"
Write-Output "vcpkg Tree: $(if ($resolvedVcpkg) { $resolvedVcpkg } else { 'MISSING (requires ffmpeg + curl x64-windows)' })"
Write-Output "CMake     : $(if ($cmakeExe) { $cmakeExe } else { 'MISSING' })"
Write-Output "Ninja     : $(if ($ninjaExe) { $ninjaExe } else { 'MISSING' })"

if ($Action -eq "check") {
    if (-not $vcvars -or -not $resolvedCuda -or -not $resolvedVcpkg -or -not $cmakeExe -or -not $ninjaExe) {
        exit 2
    }
    exit 0
}

if (-not $vcvars -or -not $resolvedCuda -or -not $resolvedVcpkg -or -not $cmakeExe -or -not $ninjaExe) {
    throw "Missing required G1 build toolchain components. Run with -Action check to inspect."
}

New-Item -ItemType Directory -Force -Path $FullBuildDir, $EngineOutDir | Out-Null

$batchLines = @(
    "@echo off",
    "call `"$vcvars`" >nul",
    "if errorlevel 1 exit /b 1",
    "set `"CUDA_PATH=$resolvedCuda`"",
    "set `"PATH=$resolvedCuda\bin;%PATH%`"",
    "set `"TEMP=$(Join-Path $WorkspaceRoot 'cache\tmp')`"",
    "set `"TMP=$(Join-Path $WorkspaceRoot 'cache\tmp')`"",
    "if not exist `"%TEMP%`" mkdir `"%TEMP%`""
)

if ($Action -eq "configure" -or $Action -eq "all") {
    $ninjaSlash = $ninjaExe -replace '\\','/'
    $kvmemSlash = $KvmemSource -replace '\\','/'
    $vcpkgSlash = $resolvedVcpkg -replace '\\','/'
    $cudaCcSlash = ($resolvedCuda -replace '\\','/') + "/bin/nvcc.exe"
    $batchLines += "echo Running CMake configure..."
    $batchLines += "`"$cmakeExe`" -S `"$NinferSource`" -B `"$FullBuildDir`" -G Ninja " +
        "-DCMAKE_BUILD_TYPE=Release " +
        "-DCMAKE_MAKE_PROGRAM=`"$ninjaSlash`" " +
        "-DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl " +
        "-DCMAKE_CUDA_COMPILER=`"$cudaCcSlash`" " +
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch " +
        "-DNINFER_KVMEM_SOURCE_DIR=`"$kvmemSlash`" " +
        "-DNINFER_VCPKG_TREE=`"$vcpkgSlash`" " +
        "-DNINFER_SHARED_RUNTIME=ON -DNINFER_WINDOWS_KERNEL_DLL=ON -DNINFER_CUDA_PRUNE_PTX=ON -DBUILD_TESTING=ON"
    $batchLines += "if errorlevel 1 exit /b %errorlevel%"
}

if ($Action -eq "build" -or $Action -eq "all") {
    $batchLines += "echo Building ninfer and ninfer-serve..."
    $batchLines += "`"$cmakeExe`" --build `"$FullBuildDir`" --parallel $Parallel --target ninfer ninfer-serve"
    $batchLines += "if errorlevel 1 exit /b %errorlevel%"
    $cudaBackendDir = Join-Path $FullBuildDir "portable\backends\cuda13"
    $batchLines += "if exist `"$cudaBackendDir`" ("
    $batchLines += "  copy /Y `"$resolvedVcpkg\bin\libz.dll`" `"$cudaBackendDir\`" >nul"
    $batchLines += "  copy /Y `"$resolvedCuda\bin\x64\cublas64_13.dll`" `"$cudaBackendDir\`" >nul"
    $batchLines += "  copy /Y `"$resolvedCuda\bin\x64\cublasLt64_13.dll`" `"$cudaBackendDir\`" >nul"
    $batchLines += ")"
}

$batchPath = Join-Path $FullBuildDir "run_g1_build.cmd"
Set-Content -Path $batchPath -Value ($batchLines -join "`r`n") -Encoding Ascii
cmd.exe /c "`"$batchPath`""
exit $LASTEXITCODE
