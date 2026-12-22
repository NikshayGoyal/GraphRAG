@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-dev.txt -c constraints-audit.txt || exit /b 1
"%PY%" -m pip check || exit /b 1
"%PY%" -m pytest -q || exit /b 1
"%PY%" -m benchmarks.link_audit check || exit /b 1
"%PY%" -m benchmarks.link_audit check --transfer || exit /b 1
echo PASS Windows checks
docker info >nul 2>&1
if errorlevel 1 (
 echo PENDING Docker engine unavailable
 exit /b 2
)
docker build -t graphrag-local-check . || exit /b 1
docker run --rm --network none graphrag-local-check python -c "from fastapi.testclient import TestClient; from api import app; c=TestClient(app); assert all(c.get(p).status_code==200 for p in ['/health','/documents','/benchmarks'])" || exit /b 1
echo PASS Docker build and in-container route checks
