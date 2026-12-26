# Starts `ferrum ota daemon` hidden and detached (Task Scheduler friendly).
# The daemon owns the public port (gateway) and runs the model backend on an internal port.
# If a legacy server still holds the port, the daemon waits until it is idle and takes over.
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$dir = Join-Path $env:USERPROFILE 'ferrum-server'
$ota = Join-Path $dir 'ferrum-ota.exe'
$cfg = Join-Path $dir 'ota\ota.json'
$port = 8080

try {
  $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$port/ota/status" -TimeoutSec 5
  if ($r.StatusCode -eq 200) { Write-Host 'ferrum ota daemon already running'; exit 0 }
} catch {}

$existing = Get-CimInstance Win32_Process | Where-Object {
  $_.Name -eq 'ferrum-ota.exe' -and $_.CommandLine -match ' ota daemon'
}
if ($existing) { Write-Host "ferrum ota daemon already starting (pid=$($existing[0].ProcessId))"; exit 0 }

$console = Join-Path $dir 'ota\daemon.console.log'
New-Item -ItemType Directory -Force -Path (Split-Path $console) | Out-Null
$cmdLine = "cmd.exe /d /s /c `"`"$ota`" ota daemon -c `"$cfg`" --port $port 1>>`"$console`" 2>&1`""
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = $cmdLine
  CurrentDirectory = $dir
  ProcessStartupInformation = $startup
}
if ($res.ReturnValue -ne 0) { Write-Host "WMI Create failed: $($res.ReturnValue)"; exit 1 }
Write-Host "ferrum ota daemon launched (pid=$($res.ProcessId))"
