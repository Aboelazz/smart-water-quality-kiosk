param(
  [Parameter(Mandatory = $true)][string]$PiHost,
  [Parameter(Mandatory = $true)][string]$PiUser
)

$ErrorActionPreference = "Stop"
$LocalEdgeDir = $PSScriptRoot
$RemoteDir = "/home/$PiUser/water_kiosk"

Write-Host "Uploading pi_edge files to ${PiUser}@${PiHost}:${RemoteDir}..."
ssh "${PiUser}@${PiHost}" "mkdir -p ${RemoteDir}"
scp "${LocalEdgeDir}\server.py" "${LocalEdgeDir}\config.json" "${LocalEdgeDir}\calibration.json" "${LocalEdgeDir}\requirements.txt" "${LocalEdgeDir}\water-kiosk.service" "${LocalEdgeDir}\setup_pi.sh" "${PiUser}@${PiHost}:${RemoteDir}/"

Write-Host "Running setup_pi.sh on Raspberry Pi 5..."
ssh -t "${PiUser}@${PiHost}" "sed -i 's/\r$//' ${RemoteDir}/setup_pi.sh && chmod +x ${RemoteDir}/setup_pi.sh && bash ${RemoteDir}/setup_pi.sh ${PiUser}"

Write-Host "Updating .env.local with NEXT_PUBLIC_PI_API_URL=http://${PiHost}:8000"
Set-Content -Path (Join-Path (Split-Path $LocalEdgeDir -Parent) ".env.local") -Value "NEXT_PUBLIC_PI_API_URL=http://${PiHost}:8000" -Encoding UTF8
Write-Host "Done! Restart the local dashboard server to pick up .env.local."
