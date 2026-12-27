@echo off
REM One-command owner TeslaCam pseudo-label + YOLOX-Nano fine-tune (Windows + RTX 3090).
setlocal
set TESLACAM=%1
if "%TESLACAM%"=="" set TESLACAM=E:\TeslaCam
powershell -ExecutionPolicy Bypass -File "%~dp0run_teslacam_finetune_3090.ps1" -TeslaCam "%TESLACAM%"
endlocal
