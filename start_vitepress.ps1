$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$NodeVersion = "v22.24.0"
$NodeFolderName = "node-$NodeVersion-win-x64"
$LocalNodeRoot = Join-Path $PSScriptRoot ".node"
$LocalNodeDir = Join-Path $LocalNodeRoot $NodeFolderName
$LocalNodeExe = Join-Path $LocalNodeDir "node.exe"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  Robotics KB - VitePress Launcher" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. Locate or download portable Node.js
$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($NodeCmd) {
    $ver = & node -v
    Write-Host "[1/3] Found system Node.js: $ver" -ForegroundColor Green
} elseif (Test-Path "C:\Program Files\nodejs\node.exe") {
    $env:PATH = "C:\Program Files\nodejs;" + $env:PATH
    $ver = & node -v
    Write-Host "[1/3] Found Node.js in Program Files: $ver" -ForegroundColor Green
} elseif (Test-Path $LocalNodeExe) {
    $env:PATH = $LocalNodeDir + ";" + $env:PATH
    $ver = & node -v
    Write-Host "[1/3] Using local portable Node.js: $ver" -ForegroundColor Green
} else {
    Write-Host "[1/3] Downloading portable Node.js $NodeVersion..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path $LocalNodeRoot | Out-Null
    $ZipPath = Join-Path $LocalNodeRoot "$NodeFolderName.zip"
    $Url = "https://nodejs.org/dist/v22.24.0/node-v22.24.0-win-x64.zip"

    Write-Host "      URL: $Url"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --progress-bar -o $ZipPath $Url
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ZipPath)) {
            throw "Failed to download Node.js zip. Please check your network."
        }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    }

    Write-Host "      Extracting portable Node.js..." -ForegroundColor Yellow
    Expand-Archive -Path $ZipPath -DestinationPath $LocalNodeRoot -Force
    Remove-Item -Path $ZipPath -Force -ErrorAction SilentlyContinue

    $env:PATH = $LocalNodeDir + ";" + $env:PATH
    $ver = & node -v
    Write-Host "[1/3] Portable Node.js ready: $ver" -ForegroundColor Green
}

# 2. Install VitePress dependencies on first run
$VitePressPkg = Join-Path $PSScriptRoot "node_modules\vitepress"
if (-not (Test-Path $VitePressPkg)) {
    Write-Host "[2/3] Installing VitePress dependencies (first run)..." -ForegroundColor Yellow
    & npm.cmd install
    if ($LASTEXITCODE -ne 0) {
        throw "npm install failed. Please share the error above."
    }
    Write-Host "[2/3] Dependencies installed." -ForegroundColor Green
} else {
    Write-Host "[2/3] Dependencies ready." -ForegroundColor Green
}

# 3. Start VitePress dev server and open browser
Write-Host "[3/3] Starting VitePress dev server (Ctrl+C to stop)..." -ForegroundColor Cyan
& npm.cmd run dev -- --open
