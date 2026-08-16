@echo off
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -Command "$envFile = Join-Path (Get-Location) '.env'; if (-not (Test-Path $envFile)) { Copy-Item '.env.example' '.env' }; $content = Get-Content $envFile -Raw; $u = [regex]::Match($content, '(?m)^GRADIO_AUTH_USERNAME=(.+)$'); $p = [regex]::Match($content, '(?m)^GRADIO_AUTH_PASSWORD=(.+)$'); if (-not $u.Success -or -not $p.Success) { Write-Error 'LAN mode requires a username and password. Start locally and configure them first.'; exit 1 }; if ($content -match 'GRADIO_SERVER_NAME=') { $content = $content -replace 'GRADIO_SERVER_NAME=.*', 'GRADIO_SERVER_NAME=0.0.0.0' } else { $content += \"`nGRADIO_SERVER_NAME=0.0.0.0`n\" }; Set-Content $envFile $content -Encoding UTF8"
if errorlevel 1 (
  pause
  exit /b 1
)
start "" "%~dp0JobFlowAgent.exe"
