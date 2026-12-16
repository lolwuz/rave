# Builds the RAVE installer: PyInstaller (dist\RAVE\RAVE.exe), then Inno Setup
# (installer\Output\RAVE-Setup-<version>.exe). Run from anywhere:
#     powershell -ExecutionPolicy Bypass -File installer\build.ps1
# Needs: pip install pyinstaller, Inno Setup 6 (winget install JRSoftware.InnoSetup).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$version = (Select-String -Path "wled_audio\__init__.py" -Pattern '__version__ = "([^"]+)"').Matches[0].Groups[1].Value
Write-Host "Building RAVE $version"

# Windows version resource for RAVE.exe (file properties / Task Manager)
$v = ($version.Split(".") + @("0", "0", "0"))[0..3] -join ", "
@"
VSVersionInfo(
  ffi=FixedFileInfo(filevers=($v), prodvers=($v), mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'lolwuz'),
      StringStruct('FileDescription', 'RAVE - concert light show for WLED'),
      StringStruct('FileVersion', '$version'),
      StringStruct('InternalName', 'RAVE'),
      StringStruct('OriginalFilename', 'RAVE.exe'),
      StringStruct('ProductName', 'RAVE'),
      StringStruct('ProductVersion', '$version')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"@ | Set-Content -Encoding UTF8 "installer\version_info.txt"

if (-not (Test-Path "models\beat_this.onnx")) {
    Write-Warning "models\beat_this.onnx not found: the installer will ship without the Beat This! model"
}

python -m installer.prepare_node
if ($LASTEXITCODE -ne 0) { throw "Could not prepare Node.js for whole-song pre-learning" }
python tools\make_icon.py
python -m PyInstaller --noconfirm --clean --distpath dist --workpath build installer\RAVE.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# the packaged window and all its pages must load (a Qt Quick module that didn't get packaged shows up here);
# the engine is not started, so no light is touched
$test = Start-Process -FilePath "dist\RAVE\RAVE.exe" -ArgumentList "--selftest" -WindowStyle Hidden -Wait -PassThru
if ($test.ExitCode -ne 0) { throw "RAVE.exe --selftest failed: $(Get-Content (Join-Path $env:TEMP 'rave-selftest.log') -Raw)" }

$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
          "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found (winget install JRSoftware.InnoSetup)" }
& $iscc "/DAppVersion=$version" "installer\RAVE.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }

Get-Item "installer\Output\RAVE-Setup-$version.exe" | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }
