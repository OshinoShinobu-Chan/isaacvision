@echo off
setlocal
call "%~1" x86 >nul
if errorlevel 1 exit /b 1
set "FLAGS=/nologo /std:c++17 /O2 /MT /EHsc /utf-8 /W3 /DUNICODE /D_UNICODE"
if "%~3"=="smoke" (
    cl %FLAGS% "%~dp0smoke.cpp" /Fe:iv-smoke.exe /link /SUBSYSTEM:WINDOWS user32.lib gdi32.lib opengl32.lib
    if errorlevel 1 exit /b 1
    set "FLAGS=%FLAGS% /DIV_SMOKE"
)
cl %FLAGS% /LD /I"%~2" "%~dp0addon.cpp" /link /OUT:IsaacVision.addon32 user32.lib gdi32.lib opengl32.lib
if errorlevel 1 exit /b 1
dumpbin /nologo /exports IsaacVision.addon32
