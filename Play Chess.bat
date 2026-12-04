@echo off
title Pressure Chess
color 0A

echo.
echo  ==========================================
echo   PRESSURE CHESS  --  Starting engine...
echo  ==========================================
echo.

:: Check stockfish exists
if not exist "%~dp0stockfish.exe" (
    echo  ERROR: stockfish.exe not found in this folder.
    echo  Place this .bat file next to stockfish.exe
    pause
    exit /b 1
)

:: Find python
set PY=
where py >nul 2>&1 && set PY=py
if "%PY%"=="" where python >nul 2>&1 && set PY=python
if "%PY%"=="" (
    echo  ERROR: Python not found. Install Python 3 from python.org
    pause
    exit /b 1
)

echo  Python found: %PY%

:: Install python-chess if missing
echo  Checking dependencies...
%PY% -c "import chess" >nul 2>&1
if errorlevel 1 (
    echo  Installing python-chess ^(first run only^)...
    %PY% -m pip install python-chess --quiet
    if errorlevel 1 (
        echo  ERROR: Could not install python-chess.
        echo  Try running manually: pip install python-chess
        pause
        exit /b 1
    )
    echo  python-chess installed OK.
) else (
    echo  python-chess OK.
)

echo  Opening browser in 2 seconds...
echo  ^(Keep this window open while playing^)
echo.

:: Open browser after short delay (background)
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:8765"

:: Start server (foreground — closing this window stops everything)
%PY% "%~dp0chess_server.py"

echo.
echo  Server stopped. Press any key to exit.
pause >nul
