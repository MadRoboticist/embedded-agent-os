@echo off
rem Sets up this PC to train Twisty's skills. Nothing needs administrator rights, and everything is in one folder.
rem What it installs is readable below. To remove it: Start menu, "Remove Twisty trainer".
title Twisty trainer
set "TWISTY_SELF=%~f0"
rem started from a newer PowerShell, the one of Windows would not find its own commands
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:TWISTY_SELF); $i=$t.LastIndexOf('#==='+' SETUP'); $d=Join-Path $env:LOCALAPPDATA 'TwistyTrainer'; New-Item -ItemType Directory -Force $d | Out-Null; [IO.File]::WriteAllText((Join-Path $d 'setup.ps1'), $t.Substring($i), (New-Object Text.UTF8Encoding $true)); & (Join-Path $d 'setup.ps1')"
if "%TWISTY_QUIET%"=="" pause
exit /b
#=== SETUP
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$dir = Join-Path $env:LOCALAPPDATA 'TwistyTrainer'
$uvVersion = '0.14.0'
$uvSha = '4599E5FCAB7F4EB1C1524C2EAD0A95F825971B5D32015CDC22477193B4B7E27F'
$torch = '2.14.0'          # with CUDA 12.6: the newest that also runs with an older NVIDIA driver
$packages = 'numpy==2.6.0', 'msvc-runtime==14.51.36231', 'pillow==13.0.0'

function Save($name, $text) { [IO.File]::WriteAllText((Join-Path $dir $name), $text, (New-Object Text.UTF8Encoding $false)) }
function Uv { & (Join-Path $dir 'uv.exe') @args; if ($LASTEXITCODE -ne 0) { throw "uv stopped with $LASTEXITCODE" } }
function Link($where, $name, $target, $arguments) {
  $l = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath($where)) $name))
  $l.TargetPath = $target; $l.Arguments = $arguments; $l.WorkingDirectory = $dir; $l.Save()
}

try {
  if (-not [Environment]::Is64BitOperatingSystem) { throw 'This needs a 64-bit Windows.' }
  $card = ''
  # Windows knows of the card also while it sleeps, or if its driver is old or missing. Only then the driver is asked
  try { $card = Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -like '*VEN_10DE*' } | Select-Object -First 1 -ExpandProperty Name } catch { }
  if (-not $card) {
    foreach ($smi in 'nvidia-smi', "$env:SystemRoot\System32\nvidia-smi.exe", "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe") {
      try { $card = & $smi --query-gpu=name --format=csv,noheader | Select-Object -First 1 } catch { }
      if ($card) { break }
    }
  }
  if ($env:TWISTY_CARD) { $card = $env:TWISTY_CARD }          # to test this without a card
  $need = if ($card) { 10 } else { 4 }
  if ((Get-PSDrive ($dir.Substring(0, 1))).Free -lt $need * 1GB) { throw "This needs $need GB of free disk space." }
  Write-Host "`n  Setting up the Twisty trainer. This takes a few minutes, and only the first time.`n"
  # an older one
  Get-Process python, pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dir\*" } | Stop-Process -Force

  Save 'settings.json' @'
{{settings.json}}
'@
  Save 'trainer.py' @'
{{trainer.py}}
'@
  Save 'lora_train.py' @'
{{lora_train.py}}
'@
  Save 'remove.ps1' @'
$dir = Join-Path $env:LOCALAPPDATA 'TwistyTrainer'
Get-Process python, pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dir\*" } | Stop-Process -Force
Start-Sleep 1
Remove-Item (Join-Path ([Environment]::GetFolderPath('Startup')) 'Twisty trainer.lnk'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'Remove Twisty trainer.lnk') -ErrorAction SilentlyContinue
Set-Location $env:TEMP
Remove-Item $dir -Recurse -Force
Write-Host 'The Twisty trainer is removed.'
Start-Sleep 3
'@

  Write-Host '  1 of 3  Fetching the installer for Python...'
  $uv = Join-Path $dir 'uv.exe'
  if (-not (Test-Path $uv) -or (& $uv --version) -notlike "uv $uvVersion*") {
    $zip = Join-Path $dir 'uv.zip'
    Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip -UseBasicParsing
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $uvSha) { Remove-Item $zip; throw 'The download was not what it should be. Try again.' }
    Expand-Archive $zip $dir -Force
    Remove-Item $zip
  }
  if ($card) { Write-Host "  2 of 3  Fetching Python and the training library for your $card, about 3 GB. This can take a while..." }
  else { Write-Host '  2 of 3  Fetching Python and the training library, about 200 MB...' }
  $env:UV_PYTHON_INSTALL_DIR = Join-Path $dir 'python'
  $env:UV_CACHE_DIR = Join-Path $dir 'cache'
  $env:UV_NO_CONFIG = '1'
  $py = Join-Path $dir 'venv\Scripts\python.exe'
  if (-not (Test-Path $py)) { Uv venv --quiet --managed-python --python 3.12 (Join-Path $dir 'venv') }
  Uv pip install --quiet --only-binary ':all:' --default-index https://pypi.org/simple --python $py @packages
  # from PyTorch itself, because PyPI has only the one without a graphics card for Windows
  if ($card) { Uv pip install --quiet --only-binary ':all:' --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu126 --python $py "torch==$torch+cu126" }
  else { Uv pip install --quiet --only-binary ':all:' --default-index https://pypi.org/simple --python $py "torch==$torch" }
  Remove-Item $env:UV_CACHE_DIR -Recurse -Force -ErrorAction SilentlyContinue
  $said = & $py (Join-Path $dir 'lora_train.py') --check
  if ($LASTEXITCODE -ne 0) { throw 'The training library does not run on this PC.' }
  $check = $said | Select-Object -Last 1 | ConvertFrom-Json
  $works = $check.gpu
  Save 'card.txt' "$card"
  if ($works) { Write-Host "          It will train on your $works." }
  elseif ($card) { Write-Host "          It will train on the processor, because your $card can't be used: $($check.why)." }
  else { Write-Host '          It will train on the processor. Windows shows no NVIDIA card in this PC.' }

  Write-Host '  3 of 3  Starting it...'
  $pyw = Join-Path $dir 'venv\Scripts\pythonw.exe'
  $run = '"' + (Join-Path $dir 'trainer.py') + '"'
  Link 'Startup' 'Twisty trainer.lnk' $pyw $run
  Link 'Programs' 'Remove Twisty trainer.lnk' 'powershell.exe' ('-NoProfile -ExecutionPolicy Bypass -File "' + (Join-Path $dir 'remove.ps1') + '"')
  Start-Process $pyw -ArgumentList $run -WorkingDirectory $dir
  Write-Host "`n  Done. It runs in the background from now on, also after a restart."
  Write-Host "  Twisty's Training tab and Robolink show what it does. You can close this window and delete the downloaded file.`n"
} catch {
  Write-Host "`n  It did not work: $($_.Exception.Message)`n" -ForegroundColor Red
  exit 1
}
