param(
    [switch]$Lan
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

if ($Lan) {
    $content = Get-Content ".env" -Raw
    $usernameMatch = [regex]::Match($content, "(?m)^GRADIO_AUTH_USERNAME=(.+)$")
    $passwordMatch = [regex]::Match($content, "(?m)^GRADIO_AUTH_PASSWORD=(.+)$")
    if (-not $usernameMatch.Success -or -not $passwordMatch.Success) {
        throw "LAN mode requires GRADIO_AUTH_USERNAME and GRADIO_AUTH_PASSWORD. Start locally and configure them first."
    }
    if ($content -match "GRADIO_SERVER_NAME=") {
        $content = $content -replace "GRADIO_SERVER_NAME=.*", "GRADIO_SERVER_NAME=0.0.0.0"
    } else {
        $content += "`nGRADIO_SERVER_NAME=0.0.0.0`n"
    }
    Set-Content ".env" $content -Encoding UTF8
}

& ".\.venv\Scripts\python.exe" "app.py"
