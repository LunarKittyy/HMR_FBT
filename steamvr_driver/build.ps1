$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw 'Visual Studio Build Tools with Desktop development with C++ are required to rebuild the driver.'
}
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'No 64-bit MSVC C++ compiler was found.' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$cmake = (Get-Command cmake -ErrorAction Stop).Source
$build = Join-Path $root 'build'
$command = '"' + $vcvars + '" >nul && "' + $cmake + '" -S "' + $root + '" -B "' + $build + '" -A x64 && "' + $cmake + '" --build "' + $build + '" --config Release && ctest --test-dir "' + $build + '" -C Release --output-on-failure'
cmd.exe /d /s /c $command
if ($LASTEXITCODE -ne 0) { throw "Native driver build failed with exit code $LASTEXITCODE" }
$destination = Join-Path $root 'hmrfbt\bin\win64'
$dll = Join-Path $destination 'driver_hmrfbt.dll'
# CMake links the driver straight into $destination (see CMakeLists.txt). Do not copy anything
# over it from build\Release: that folder can hold a stale DLL from an older build configuration,
# and a stale DLL without the entry point makes SteamVR skip the driver silently.
if (-not (Test-Path -LiteralPath $dll)) { throw "The build finished without $dll" }
if (-not [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($dll)).Contains('HmdDriverFactory')) {
    throw "The built driver does not export HmdDriverFactory, so SteamVR would not load it"
}
Write-Host "Built $dll"
