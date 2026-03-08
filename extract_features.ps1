# ClipCatch AI - Visual Features Extractor (PowerShell)
# Extracts visual features from video and generates detailed log

param(
    [Parameter(Mandatory=$false, Position=0)]
    [string]$VideoPath,
    
    [Parameter(Mandatory=$false)]
    [Alias('o')]
    [string]$Output = 'outputs/visual_features.log',
    
    [Parameter(Mandatory=$false)]
    [Alias('s')]
    [float]$SampleRate = 1.0,
    
    [switch]$Help
)

# Display help
if ($Help -or -not $VideoPath) {
    Write-Host ""
    Write-Host "ClipCatch AI - Visual Features Extractor" -ForegroundColor Cyan
    Write-Host "=========================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "USAGE:" -ForegroundColor Yellow
    Write-Host "  .\extract_features.ps1 <video_path> [options]" -ForegroundColor White
    Write-Host ""
    Write-Host "OPTIONS:" -ForegroundColor Yellow
    Write-Host "  -Output, -o <path>        Output log file (default: outputs/visual_features.log)" -ForegroundColor White
    Write-Host "  -SampleRate, -s <fps>     Sample rate in fps (default: 1.0)" -ForegroundColor White
    Write-Host "  -Help                     Show this help message" -ForegroundColor White
    Write-Host ""
    Write-Host "EXAMPLES:" -ForegroundColor Yellow
    Write-Host "  .\extract_features.ps1 my_video.mp4" -ForegroundColor White
    Write-Host "  .\extract_features.ps1 my_video.mp4 -Output logs/analysis.log" -ForegroundColor White
    Write-Host "  .\extract_features.ps1 my_video.mp4 -SampleRate 2.0" -ForegroundColor White
    Write-Host ""
    exit 1
}
}

Write-Host ""
Write-Host "ClipCatch AI - Visual Features Extractor" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host ""

# Build arguments
$pythonArgs = @($VideoPath)

if ($Output) {
    $pythonArgs += '--output', $Output
}

if ($SampleRate -ne 1.0) {
    $pythonArgs += '--sample-rate', $SampleRate
}

# Run the Python script
Write-Host "Running feature extraction..." -ForegroundColor Green
Write-Host ""

& python generate_visual_log.py @pythonArgs

$exitCode = $LASTEXITCODE

Write-Host ""
if ($exitCode -eq 0) {
    Write-Host "✓ Feature extraction complete!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Log location: $Output" -ForegroundColor Cyan
    Write-Host "You can open the log file to view detailed analysis." -ForegroundColor Gray
    Write-Host ""
} else {
    Write-Host "✗ Feature extraction failed (exit code: $exitCode)" -ForegroundColor Red
}

exit $exitCode
