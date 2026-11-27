$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path $Csc)) {
    throw "C# compiler not found at $Csc"
}

$OutExe = Join-Path $Root "HMR_FBT.exe"
$Src = Join-Path $PSScriptRoot "HMRFBTLauncher.cs"

& $Csc /nologo /optimize+ /platform:x64 /target:winexe `
    /r:System.dll `
    /r:System.Windows.Forms.dll `
    /r:System.IO.Compression.dll `
    /r:System.IO.Compression.FileSystem.dll `
    /out:$OutExe `
    $Src

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Built $OutExe"
