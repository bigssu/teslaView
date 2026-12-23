# Installs the Python environment, network code and weights under the installation directory.
#   powershell -ExecutionPolicy Bypass -File ai\setup.ps1
# Needs Windows x64, an NVIDIA card with a driver for CUDA 12.8 (572 or newer), Python 3.12 from python.org, the
# Visual C++ 2015-2022 Redistributable (x64) and about 25 GB. Running it again repairs or completes the installation.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # PowerShell 5 downloads many times slower with the bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root = Split-Path $PSScriptRoot
$python = "$root\.venv\Scripts\python.exe"

function Run {
    $exe, $rest = $args
    & $exe $rest
    if ($LASTEXITCODE) { throw "failed: $args" }
}

# A source archive of one commit; needs no git.
function Get-Source($repo, $commit, $folder) {
    $target = "$root\third_party\$folder"
    if ((Test-Path "$target\.commit") -and (Get-Content "$target\.commit") -eq $commit) { return }
    Write-Host "source $repo"
    $work = "$root\third_party\.new"
    if (Test-Path $work) { Remove-Item $work -Recurse -Force }
    New-Item $work -ItemType Directory -Force | Out-Null
    Invoke-WebRequest "https://github.com/$repo/archive/$commit.zip" -OutFile "$work\source.zip" -UseBasicParsing
    Expand-Archive "$work\source.zip" "$work\source"
    if (Test-Path $target) { Remove-Item $target -Recurse -Force }
    New-Item (Split-Path $target) -ItemType Directory -Force | Out-Null
    $top = (Get-ChildItem "$work\source")[0].FullName
    Move-Item $top $target
    Set-Content "$target\.commit" $commit
    Remove-Item $work -Recurse -Force
}

if ($root.Length -gt 70) { throw "move the installation to a shorter path: Windows limits paths to 260 characters" }
if ($env:SystemRoot -and -not (Test-Path "$env:SystemRoot\System32\vcruntime140_1.dll")) { throw 'install the Visual C++ Redistributable first: https://aka.ms/vs/17/release/vc_redist.x64.exe' }
Run nvidia-smi '--query-gpu=name,memory.total,driver_version' '--format=csv'
$driver = [version](& nvidia-smi '--query-gpu=driver_version' '--format=csv,noheader' | Select-Object -First 1)
if ($driver.Major -lt 572) { throw "update the NVIDIA driver first: version $driver is installed, 572 or newer is needed" }
# pip comes last: without it an interrupted installation starts again.
if (-not (Test-Path "$root\.venv\Scripts\pip.exe")) { Run py '-3.12' '-m' venv "$root\.venv" }
Run $python '-m' pip install '--disable-pip-version-check' '-r' "$PSScriptRoot\requirements.txt"
Get-Source 'ByteDance-Seed/Depth-Anything-3' '3d835ec1a5802d64a8b8b15f817a1ab54809bfe4' 'Depth-Anything-3'
Get-Source 'nv-tlabs/Difix3D' 'c76edc595586e16732c91ddee82f3a6d83a8a9cc' 'Difix3D'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1' # without developer mode the cache holds plain files; nothing is doubled
Run $python "$PSScriptRoot\gpu.py"
Run $python "$PSScriptRoot\check.py"
Write-Host 'Ready.'
