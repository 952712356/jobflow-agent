$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = "python"
if (Test-Path ".\.venv\Scripts\python.exe") {
    $Python = ".\.venv\Scripts\python.exe"
}

& $Python -m pip install -r requirements.txt -r requirements-build.txt
& $Python -m PyInstaller --clean --noconfirm JobFlowAgent.spec

& $Python scripts\prepare_portable.py --clean-data --zip

Write-Host ""
Write-Host "Build complete:"
Write-Host (Join-Path $ProjectRoot "dist\JobFlowAgent\JobFlowAgent.exe")
Write-Host ""
Write-Host "Copy the whole dist\JobFlowAgent folder to another Windows computer and double-click JobFlowAgent.exe."
