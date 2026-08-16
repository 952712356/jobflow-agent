@echo off
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -Command "$envFile = Join-Path (Get-Location) '.env'; if (-not (Test-Path $envFile)) { Copy-Item '.env.example' '.env' }; $content = Get-Content $envFile -Raw; if ($content -match 'GRADIO_SERVER_NAME=') { $content = $content -replace 'GRADIO_SERVER_NAME=.*', 'GRADIO_SERVER_NAME=127.0.0.1' } else { $content += \"`nGRADIO_SERVER_NAME=127.0.0.1`n\" }; Set-Content $envFile $content -Encoding UTF8"
start "" "%~dp0JobFlowAgent.exe"
