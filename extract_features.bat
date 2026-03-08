@echo off
REM Extract Visual Features and Generate Log - Windows Batch Script
REM Usage: extract_features.bat <video_path> [options]

setlocal enabledelayedexpansion

if "%1"=="" (
    echo.
    echo ClipCatch AI - Visual Features Extractor
    echo =========================================
    echo.
    echo Usage: extract_features.bat ^<video_path^> [options]
    echo.
    echo Options:
    echo   --output, -o ^<path^>        Output log file (default: outputs/visual_features.log^)
    echo   --sample-rate, -s ^<fps^>    Sample rate in fps (default: 1.0^)
    echo.
    echo Examples:
    echo   extract_features.bat my_video.mp4
    echo   extract_features.bat my_video.mp4 --output logs/analysis.log
    echo   extract_features.bat my_video.mp4 --sample-rate 2.0
    echo.
    exit /b 1
)

echo.
echo ClipCatch AI - Visual Features Extractor
echo =========================================
echo.

python generate_visual_log.py %*

echo.
if %errorlevel% equ 0 (
    echo ✓ Feature extraction complete!
    echo.
    echo Log location: outputs/visual_features.log
    echo You can open the log file to view detailed analysis.
) else (
    echo ✗ Feature extraction failed (exit code: %errorlevel%^)
)

endlocal
