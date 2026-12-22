# Start an ephemeral Cloudflare Quick Tunnel to expose RoadWatch AI (port 8000) to mobile edge nodes.
# Requires cloudflared: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/

param(
    [int]$Port = 8000
)

if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    Write-Error "cloudflared is not installed. Install it first (e.g. winget install Cloudflare.cloudflared)."
    exit 1
}

Write-Host "Starting Cloudflare Tunnel -> http://127.0.0.1:$Port ..."
cloudflared tunnel --url "http://127.0.0.1:$Port"
