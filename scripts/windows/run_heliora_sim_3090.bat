@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_heliora_sim_3090.ps1" %*
pause
