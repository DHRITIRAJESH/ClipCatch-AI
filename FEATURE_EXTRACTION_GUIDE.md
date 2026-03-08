# Visual Features Log Extraction Guide

This guide covers how to extract visual features from videos and generate detailed analysis logs.

## Quick Start

### PowerShell (Recommended for Windows 10/11)

```powershell
cd D:\Projects\Clipcatch\ClipCatch-AI
.\extract_features.ps1 your_video.mp4
```

### Command Prompt (Windows)

```cmd
cd D:\Projects\Clipcatch\ClipCatch-AI
extract_features.bat your_video.mp4
```

### Direct Python Command

```powershell
cd D:\Projects\Clipcatch\ClipCatch-AI
python generate_visual_log.py your_video.mp4
```

## Command Options

### Basic Usage

```powershell
# Use default output location (outputs/visual_features.log)
.\extract_features.ps1 my_video.mp4
```

### Custom Output Location

```powershell
# Save to custom path
.\extract_features.ps1 my_video.mp4 -Output logs/my_analysis.log

# Or with Python directly
python generate_visual_log.py my_video.mp4 --output logs/my_analysis.log
python generate_visual_log.py my_video.mp4 -o logs/my_analysis.log
```

### Custom Sample Rate

```powershell
# Analyze 2 frames per second instead of 1
.\extract_features.ps1 my_video.mp4 -SampleRate 2.0

# Or with Python directly
python generate_visual_log.py my_video.mp4 --sample-rate 2.0
python generate_visual_log.py my_video.mp4 -s 2.0
```

### Combined Options

```powershell
# All together
.\extract_features.ps1 my_video.mp4 -Output logs/analysis.log -SampleRate 2.0
```

## Output Format

The generated log file contains:

```
===============================================================================
VISUAL FEATURES EXTRACTION LOG
===============================================================================
Timestamp: 2026-03-07T14:30:45.123456
Video Path: my_video.mp4
Sample Rate: 1.0 fps

STAGE 1: Extracting Video Metadata
───────────────────────────────────────────────────────────────────────────────
  FPS: 30.00
  Resolution: 1920x1080
  Duration: 120.45 seconds
  Total frames: 3613
✓ Video metadata extracted

STAGE 2: Detecting Scene Changes
───────────────────────────────────────────────────────────────────────────────
  Total scene changes detected: 5
  Scene change ratio: 4.27%
  First scene change at: 12.50s
  Last scene change at: 95.20s
✓ Scene changes detected

STAGE 3: Computing Motion Intensity
───────────────────────────────────────────────────────────────────────────────
  Motion Mean: 2.154321
  Motion Std Dev: 0.876543
  Motion Max: 5.432100
  Motion Min: 0.123456
  High motion segments (>2σ): 15
✓ Motion intensity computed

STAGE 4: Analyzing Brightness Variance
───────────────────────────────────────────────────────────────────────────────
  Brightness Mean: 128.45
  Brightness Std Dev: 23.67
  Brightness Variance: 560.27
  Min Brightness: 45.00
  Max Brightness: 245.00
✓ Brightness variance analyzed

STAGE 5: Detecting Faces
───────────────────────────────────────────────────────────────────────────────
  Face presence ratio: 85.30%
  Max faces detected in frame: 2
  Average faces per frame: 1.23
  Frames with faces: 97 / 120
✓ Face detection completed

STAGE 6: Computing Visual Saliency
───────────────────────────────────────────────────────────────────────────────
  Saliency Mean: 0.234567
  Saliency Std Dev: 0.123456
  Saliency Max: 0.987654
  Saliency Min: 0.012345
  High saliency peaks (>1σ): 8
✓ Visual saliency computed

FEATURE SUMMARY
===============================================================================
Video Duration: 120.45s
Total Time Windows Analyzed: 120
Scene Changes: 5 (4.2%)
Motion Energy: Mean=2.1543, Range=[0.1235, 5.4321]
Brightness: Mean=128.5, StdDev=23.7
Faces Detected: 97 windows with faces
Visual Interest (Saliency): Mean=0.2346, 8 peak moments

TOP 5 MOST SALIENT MOMENTS (Likely Viral Clip Candidates)
───────────────────────────────────────────────────────────────────────────────
  #1: 45.23s | Saliency=0.8234 | Motion=3.456 | Scene Change=YES
  #2: 72.15s | Saliency=0.7891 | Motion=2.987 | Scene Change=NO
  #3: 23.45s | Saliency=0.7123 | Motion=3.123 | Scene Change=YES
  #4: 98.76s | Saliency=0.6789 | Motion=2.543 | Scene Change=NO
  #5: 55.44s | Saliency=0.6234 | Motion=2.234 | Scene Change=NO

===============================================================================
✓ LOG GENERATION COMPLETE
Log saved to: outputs/visual_features.log
===============================================================================
```

## Log Interpretation

### Scene Changes
- Indicates scene cuts, transitions, or abrupt visual changes
- High count = video has many cuts (good for creating multiple clips)
- Low count = static video with few transitions

### Motion Intensity
- Measures how much pixel movement occurs
- **High motion** = action scenes, excitement, engagement
- **Low motion** = talking heads, static content
- Use high-motion timestamps for action-oriented clips

### Brightness Variance
- Measures lighting changes over time
- High variance = visual interest, lighting effects
- Low variance = consistent lighting throughout

### Face Detection
- Percentage of frames showing faces
- High ratio = person-focused content (vlogs, podcasts)
- Low ratio = landscape/object-focused content

### Visual Saliency
- **Combined visual interest score** (0-1 scale)
- Highest saliency moments = most likely viral clips
- Use top 5 moments as candidates for video highlights

## Examples

### Example 1: Quick Analysis

```powershell
.\extract_features.ps1 gameplay.mp4
```

Creates: `outputs/visual_features.log`

### Example 2: High-FPS Analysis

```powershell
.\extract_features.ps1 concert_footage.mp4 -SampleRate 5.0
```

Analyzes 5 frames per second (more detailed but slower)

### Example 3: Organized Output

```powershell
.\extract_features.ps1 podcast_episode.mp4 -Output "analysis/ep_001_features.log"
```

Creates: `analysis/ep_001_features.log`

## Combining with ClipCatch

Use the generated log to find the best moments, then use those timestamps with ClipCatch:

```powershell
# 1. Extract features
.\extract_features.ps1 video.mp4

# 2. View the log to see top viral moments
type outputs/visual_features.log | Select-String "TOP 5"

# 3. Use those timestamps to generate clips via web interface or API
```

## Troubleshooting

### "Video file not found"
```powershell
# Check file exists and use full path if needed
.\extract_features.ps1 "C:\Videos\my_video.mp4"
```

### "ModuleNotFoundError: No module named 'cv2'"
```powershell
# Install OpenCV
pip install opencv-python
```

### Slow Processing
```powershell
# Use lower sample rate to process fewer frames
.\extract_features.ps1 video.mp4 -SampleRate 0.5  # Every 2 seconds
```

### High CPU Usage
```powershell
# Reduce sample rate
.\extract_features.ps1 video.mp4 -SampleRate 0.2  # Every 5 seconds
```

## Performance Notes

- **Default (1.0 fps)**: ~1 second per 1 second of video
- **High (5.0 fps)**: ~5 seconds per 1 second of video
- **Low (0.5 fps)**: ~0.2 seconds per 1 second of video

For a 60-minute video at default settings, expect ~60 minutes of processing time.

## Integration with ClipCatch Web App

Logs are also generated automatically when using the web interface:

1. Upload video via web app
2. Analysis runs automatically with logging
3. "Download Visual Features Log" button appears
4. Click to download the complete analysis

---

Need help? Check the log file for detailed analysis of your video! 📊
