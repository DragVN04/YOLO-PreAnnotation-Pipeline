$ErrorActionPreference = "Stop"
$ProjectRoot = "D:\AI20K\YOLO-PreAnnotation-Pipeline"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $ProjectRoot "outputs"

if (-not (Test-Path $Python)) { throw "Project virtualenv Python not found: $Python" }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }

while ($true) {
    $listener = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($listener) {
        Start-Sleep -Seconds 10
        continue
    }

    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $stdoutLog = Join-Path $LogDir "boxdraft-server-$stamp.log"
    $stderrLog = Join-Path $LogDir "boxdraft-server-error-$stamp.log"
    try {
        Start-Process -FilePath $Python -ArgumentList "-m uvicorn scripts.dashboard:app --host 127.0.0.1 --port 8000" -WorkingDirectory $ProjectRoot -WindowStyle Hidden -Wait -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
    }
    catch {
        Add-Content -Path $stderrLog -Value ("[{0}] {1}" -f (Get-Date -Format o), $_.Exception.Message)
    }
    Start-Sleep -Seconds 5
}
