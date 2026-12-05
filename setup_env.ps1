# Burun3D - Windows / PowerShell kurulum betigi
# Kullanim (proje klasorunde):
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\setup_env.ps1
# Onkosul: Python 3.11 (py -3.11 ya da uv), Git, NVIDIA surucu >= 570 (RTX 50 serisi icin)

$ErrorActionPreference = "Stop"

# PowerShell 5.1'de native komut hatasi betigi durdurmaz -> her adimdan sonra kontrol
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what basarisiz (cikis kodu $LASTEXITCODE)" } }

function Find-Python311 {
  # 1) py launcher  2) uv ile yonetilen Python (yoksa kurar)  3) PATH'teki python
  if (Get-Command py -ErrorAction SilentlyContinue) {
    $p = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null)
    if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
  }
  if (Get-Command uv -ErrorAction SilentlyContinue) {
    $p = (& uv python find 3.11 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $p) {
      & uv python install 3.11 --system-certs 2>$null | Out-Null
      $p = (& uv python find 3.11 2>$null)
    }
    if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
  }
  $p = (& python -c "import sys; assert sys.version_info[:2]==(3,11); print(sys.executable)" 2>$null)
  if ($LASTEXITCODE -eq 0 -and $p) { return $p.Trim() }
  throw "Python 3.11 bulunamadi. Kur: 'uv python install 3.11' veya python.org (py launcher ile)."
}

Write-Host "== 1/6 Klasor yapisi ==" -ForegroundColor Cyan
$dirs = @(
  "backend\app", "backend\app\pipeline", "backend\app\nose",
  "frontend", "assets\flame", "assets\mediapipe", "assets\vggt",
  "third_party", "sessions", "tools", "docs"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

Write-Host "== 2/6 Sanal ortam (Python 3.11) ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  $py311 = Find-Python311
  Write-Host "   Python: $py311"
  & $py311 -m venv .venv; Assert-Ok "venv olusturma"
}
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel setuptools; Assert-Ok "pip guncelleme"

Write-Host "== 3/6 PyTorch (CUDA 12.8, RTX 5070 / sm_120) ==" -ForegroundColor Cyan
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128; Assert-Ok "PyTorch kurulumu"

Write-Host "== 4/6 Diger paketler ==" -ForegroundColor Cyan
pip install -r requirements.txt; Assert-Ok "requirements kurulumu"

Write-Host "== 5/6 VGGT kodu (requirements.txt'si KURULMAZ: torch'u eski surume dusurur) ==" -ForegroundColor Cyan
if (-not (Test-Path "third_party\vggt")) {
  git clone --depth 1 https://github.com/facebookresearch/vggt.git third_party\vggt; Assert-Ok "VGGT git clone"
}

Write-Host "== 6/6 Model dosyalari (MediaPipe + VGGT agirliklari, ~5 GB) ==" -ForegroundColor Cyan
python tools\download_models.py; Assert-Ok "model indirme"

Write-Host ""
Write-Host "Kurulum bitti. Simdi calistir:  python tools\check_env.py" -ForegroundColor Green
