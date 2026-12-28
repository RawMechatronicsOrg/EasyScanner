@echo off
rem run_gsplat.bat SCRIPT ARGS: the training and the rendering on Windows, where gsplat builds its kernels with MSVC and CUDA.
rem GSPLAT_PYTHON is the Python that has torch with CUDA and gsplat; python on PATH unless set.
setlocal
if not defined GSPLAT_PYTHON set "GSPLAT_PYTHON=python"
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_HOME=%CUDA_PATH%"
set "CL=/Zc:preprocessor"
set "NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor"
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=0"
"%GSPLAT_PYTHON%" %*
