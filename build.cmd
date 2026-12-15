@echo off
rem Builds the native libraries in fleetsize\native with the Microsoft C++ compiler.
rem Needs Visual Studio or the Build Tools for Visual Studio with "Desktop development with C++".
setlocal
if defined VSCMD_VER goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novs
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto novs
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto novs
:build
pushd "%~dp0fleetsize\native"
for %%f in (core fixing weighted multi color wright) do (
  cl /nologo /std:c++17 /EHsc /O2 /DNDEBUG /LD %%f.cpp /link /OUT:%%f.dll
  if errorlevel 1 (
    echo Build of %%f.dll failed.
    popd
    exit /b 1
  )
)
del /q *.obj *.exp *.lib 2>nul
popd
echo All libraries built.
exit /b 0
:novs
echo Could not find the Microsoft C++ build tools. Install "Desktop development with C++" with Visual Studio or the
echo Build Tools for Visual Studio, or run this file from an "x64 Native Tools Command Prompt".
exit /b 1
