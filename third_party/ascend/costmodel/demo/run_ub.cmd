@echo off
setlocal EnableDelayedExpansion
if not defined UB_WSL_DISTRO set "UB_WSL_DISTRO=Ubuntu-vTriton"
pushd "%~dp0" || exit /b 1
wsl.exe -d !UB_WSL_DISTRO! -- bash ./run.sh %*
set "rc=%errorlevel%"
popd
exit /b %rc%
