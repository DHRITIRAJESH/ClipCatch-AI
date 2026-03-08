"""
Visual Features Log Generator
Extracts and logs visual features from video clips
"""

import sys
import json
import logging
from pathlib import Path
from datetime import datetime
import numpy as np

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from features.visual import VisualFeatureExtractor


def setup_logger(log_file='visual_features.log'):
    """Configure logging to file and console"""
    logger = logging.getLogger('VisualFeaturesLogger')
    logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # File handler
    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def extract_and_log_visual_features(video_path, sample_rate=1.0, log_file='outputs/visual_features.log'):
    """
    Extract visual features from video and log to file
    
    Args:
        video_path: Path to video file
        sample_rate: Frames per second to analyze (1.0 = every second)
        log_file: Output log file name (default: outputs/visual_features.log)
    """
    # Ensure output directory exists
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = str(log_path)
    
    logger = setup_logger(log_file)
    
    logger.info('=' * 80)
    logger.info('VISUAL FEATURES EXTRACTION LOG')
    logger.info('=' * 80)
    logger.info(f'Timestamp: {datetime.now().isoformat()}')
    logger.info(f'Video Path: {video_path}')
    logger.info(f'Sample Rate: {sample_rate} fps')
    logger.info('')
    
    try:
        # Check if video exists
        video_file = Path(video_path)
        if not video_file.exists():
            logger.error(f'Video file not found: {video_path}')
            return False
        
        logger.info(f'Video file size: {video_file.stat().st_size / (1024*1024):.2f} MB')
        logger.info('')
        
        # Initialize extractor
        logger.info('Initializing Visual Feature Extractor...')
        extractor = VisualFeatureExtractor(sample_rate=sample_rate)
        logger.info('✓ Extractor initialized')
        logger.info('')
        
        # Extract features
        logger.info('STAGE 1: Extracting Video Metadata')
        logger.info('-' * 80)
        video_info = extractor.get_video_info(video_path)
        logger.info(f'  FPS: {video_info["fps"]:.2f}')
        logger.info(f'  Resolution: {video_info["width"]}x{video_info["height"]}')
        logger.info(f'  Duration: {video_info["duration"]:.2f} seconds')
        logger.info(f'  Total frames: {int(video_info["duration"] * video_info["fps"])}')
        logger.info('✓ Video metadata extracted')
        logger.info('')
        
        logger.info('STAGE 2: Detecting Scene Changes')
        logger.info('-' * 80)
        scene_changes, sc_timestamps = extractor.detect_scene_changes(video_path)
        scene_count = np.sum(scene_changes)
        logger.info(f'  Total scene changes detected: {int(scene_count)}')
        logger.info(f'  Scene change ratio: {float(scene_count) / len(scene_changes) * 100:.2f}%')
        logger.info(f'  Sample rate: {len(sc_timestamps)} time windows')
        if scene_count > 0:
            scene_times = sc_timestamps[scene_changes > 0]
            logger.info(f'  First scene change at: {float(scene_times[0]):.2f}s')
            logger.info(f'  Last scene change at: {float(scene_times[-1]):.2f}s')
        logger.info('✓ Scene changes detected')
        logger.info('')
        
        logger.info('STAGE 3: Computing Motion Intensity')
        logger.info('-' * 80)
        motion, motion_timestamps = extractor.compute_motion_intensity(video_path)
        motion_mean = float(np.mean(motion))
        motion_std = float(np.std(motion))
        motion_max = float(np.max(motion))
        motion_min = float(np.min(motion))
        logger.info(f'  Motion Mean: {motion_mean:.6f}')
        logger.info(f'  Motion Std Dev: {motion_std:.6f}')
        logger.info(f'  Motion Max: {motion_max:.6f}')
        logger.info(f'  Motion Min: {motion_min:.6f}')
        logger.info(f'  High motion segments (>2σ): {int(np.sum(motion > motion_mean + 2*motion_std))}')
        logger.info('✓ Motion intensity computed')
        logger.info('')
        
        logger.info('STAGE 4: Analyzing Brightness Variance')
        logger.info('-' * 80)
        brightness, brightness_timestamps = extractor.compute_brightness_variance(video_path)
        brightness_mean = float(np.mean(brightness))
        brightness_std = float(np.std(brightness))
        brightness_var = float(np.var(brightness))
        logger.info(f'  Brightness Mean: {brightness_mean:.2f}')
        logger.info(f'  Brightness Std Dev: {brightness_std:.2f}')
        logger.info(f'  Brightness Variance: {brightness_var:.2f}')
        logger.info(f'  Min Brightness: {float(np.min(brightness)):.2f}')
        logger.info(f'  Max Brightness: {float(np.max(brightness)):.2f}')
        logger.info('✓ Brightness variance analyzed')
        logger.info('')
        
        logger.info('STAGE 5: Detecting Faces')
        logger.info('-' * 80)
        faces, face_timestamps = extractor.detect_faces(video_path)
        face_presence = float(np.mean(faces > 0) * 100)
        face_max = int(np.max(faces))
        face_mean = float(np.mean(faces))
        logger.info(f'  Face presence ratio: {face_presence:.2f}%')
        logger.info(f'  Max faces detected in frame: {face_max}')
        logger.info(f'  Average faces per frame: {face_mean:.2f}')
        logger.info(f'  Frames with faces: {int(np.sum(faces > 0))} / {len(faces)}')
        logger.info('✓ Face detection completed')
        logger.info('')
        
        logger.info('STAGE 6: Computing Visual Saliency')
        logger.info('-' * 80)
        # Align features to common length
        min_len = min(len(sc_timestamps), len(motion_timestamps), 
                     len(brightness_timestamps), len(face_timestamps))
        motion_aligned = motion[:min_len]
        brightness_aligned = brightness[:min_len]
        scene_changes_aligned = scene_changes[:min_len]
        saliency = extractor.compute_visual_saliency(scene_changes_aligned, motion_aligned, brightness_aligned)
        saliency_mean = float(np.mean(saliency))
        saliency_std = float(np.std(saliency))
        saliency_max = float(np.max(saliency))
        saliency_min = float(np.min(saliency))
        logger.info(f'  Saliency Mean: {saliency_mean:.6f}')
        logger.info(f'  Saliency Std Dev: {saliency_std:.6f}')
        logger.info(f'  Saliency Max: {saliency_max:.6f}')
        logger.info(f'  Saliency Min: {saliency_min:.6f}')
        
        # Find peaks
        saliency_threshold = saliency_mean + saliency_std
        peak_count = int(np.sum(saliency > saliency_threshold))
        logger.info(f'  High saliency peaks (>1σ): {peak_count}')
        logger.info('✓ Visual saliency computed')
        logger.info('')
        
        logger.info('FEATURE SUMMARY')
        logger.info('=' * 80)
        logger.info(f'Video Duration: {video_info["duration"]:.2f}s')
        logger.info(f'Total Time Windows Analyzed: {min_len}')
        logger.info(f'Scene Changes: {int(scene_count)} ({float(scene_count)/len(scene_changes)*100:.1f}%)')
        logger.info(f'Motion Energy: Mean={motion_mean:.4f}, Range=[{motion_min:.4f}, {motion_max:.4f}]')
        logger.info(f'Brightness: Mean={brightness_mean:.1f}, StdDev={brightness_std:.1f}')
        logger.info(f'Faces Detected: {int(np.sum(faces > 0))} windows with faces')
        logger.info(f'Visual Interest (Saliency): Mean={saliency_mean:.4f}, {peak_count} peak moments')
        logger.info('')
        
        logger.info('TOP 5 MOST SALIENT MOMENTS (Likely Viral Clip Candidates)')
        logger.info('-' * 80)
        top_indices = np.argsort(saliency)[-5:][::-1]
        aligned_timestamps = sc_timestamps[:min_len]
        for rank, idx in enumerate(top_indices, 1):
            timestamp = float(aligned_timestamps[idx])
            sal_score = float(saliency[idx])
            motion_val = float(motion_aligned[idx])
            scene = "YES" if scene_changes_aligned[idx] > 0 else "NO"
            logger.info(f'  #{rank}: {timestamp:.2f}s | Saliency={sal_score:.4f} | '
                       f'Motion={motion_val:.4f} | Scene Change={scene}')
        logger.info('')
        
        # Log frame-averaged data for every 10 frames
        logger.info('FRAME-BY-FRAME ANALYSIS (Averaged per 10-Frame Chunks)')
        logger.info('-' * 80)
        
        # Get video FPS and calculate 10-frame intervals
        fps = video_info['fps']
        frames_per_chunk = 10
        seconds_per_chunk = frames_per_chunk / fps
        
        # Get total frames from video metadata
        total_frames = int(video_info['duration'] * fps)
        
        # Create chunks based on ACTUAL FRAME COUNT (not sampled data)
        num_chunks = int(np.ceil(total_frames / frames_per_chunk))
        
        logger.info(f'Total frames in video: {total_frames}')
        logger.info(f'Frames per chunk: {frames_per_chunk}')
        logger.info(f'Total data points to generate: {num_chunks}')
        logger.info('-' * 100)
        logger.info(f'{"Frame":<8} | {"Time(s)":<8} | {"Motion":<10} | {"Brightness":<12} | {"Saliency":<10} | {"Faces":<6} | {"Description"}')
        logger.info('-' * 100)
        
        # Iterate through chunks and find matching sample points
        for chunk_idx in range(num_chunks):
            # Calculate time range for this chunk
            chunk_start_frame = chunk_idx * frames_per_chunk
            chunk_end_frame = min((chunk_idx + 1) * frames_per_chunk, total_frames)
            chunk_start_time = chunk_start_frame / fps
            chunk_end_time = chunk_end_frame / fps
            chunk_center_time = (chunk_start_time + chunk_end_time) / 2
            chunk_center_frame = (chunk_start_frame + chunk_end_frame) / 2
            
            # Find all sample points that fall within this chunk's time range
            chunk_indices = np.where((aligned_timestamps >= chunk_start_time) & 
                                    (aligned_timestamps < chunk_end_time))[0]
            
            if len(chunk_indices) > 0:
                # Average features from samples in this chunk
                chunk_motion = float(np.mean(motion_aligned[chunk_indices]))
                chunk_brightness = float(np.mean(brightness_aligned[chunk_indices]))
                chunk_saliency = float(np.mean(saliency[chunk_indices]))
                
                # Handle faces carefully
                faces_subset = faces[:len(faces)]
                if len(chunk_indices) <= len(faces_subset):
                    chunk_faces = int(np.mean(faces_subset[chunk_indices]))
                else:
                    chunk_faces = int(np.mean(faces_subset))
                
                # Determine description based on values
                desc_parts = []
                if chunk_motion > motion_mean + motion_std:
                    desc_parts.append("High Motion")
                elif chunk_motion > motion_mean:
                    desc_parts.append("Moderate Motion")
                else:
                    desc_parts.append("Low Motion")
                    
                if chunk_saliency > saliency_mean + saliency_std:
                    desc_parts.append("Viral Peak")
                elif chunk_saliency > saliency_mean:
                    desc_parts.append("Above Avg Interest")
                
                if chunk_faces > 1:
                    desc_parts.append(f"{chunk_faces} Faces")
                elif chunk_faces == 1:
                    desc_parts.append("1 Face")
                    
                description = " | ".join(desc_parts) if desc_parts else "Normal"
                
                logger.info(f'{int(chunk_center_frame):<8} | {chunk_center_time:<8.2f} | {chunk_motion:<10.4f} | {chunk_brightness:<12.2f} | '
                           f'{chunk_saliency:<10.4f} | {chunk_faces:<6} | {description}')
        
        logger.info('-' * 100)
        logger.info('')
        
        logger.info('=' * 80)
        logger.info(f'✓ LOG GENERATION COMPLETE')
        logger.info(f'Log saved to: {log_file}')
        logger.info('=' * 80)
        
        return True
        
    except Exception as e:
        logger.error(f'✗ Error extracting visual features: {str(e)}', exc_info=True)
        return False


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Extract visual features from video and generate detailed analysis log',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_visual_log.py my_video.mp4
  python generate_visual_log.py my_video.mp4 --output logs/analysis.log
  python generate_visual_log.py my_video.mp4 --sample-rate 2.0

Output:
  Generates a detailed log file with:
  - Video metadata
  - Scene change detection
  - Motion intensity analysis
  - Brightness variance
  - Face detection results
  - Visual saliency scores
  - Top viral clip candidates
        """
    )
    parser.add_argument('video_path', nargs='?', help='Path to video file')
    parser.add_argument('--output', '-o', default='outputs/visual_features.log', 
                       help='Output log file (default: outputs/visual_features.log)')
    parser.add_argument('--sample-rate', '-s', type=float, default=1.0,
                       help='Sample rate in fps (default: 1.0)')
    
    args = parser.parse_args()
    
    if not args.video_path:
        parser.print_help()
        sys.exit(1)
    
    print("\n" + "="*80)
    print("ClipCatch AI - Visual Features Extractor")
    print("="*80)
    print(f"Video: {args.video_path}")
    print(f"Output: {args.output}")
    print(f"Sample Rate: {args.sample_rate} fps")
    print("="*80 + "\n")
    
    success = extract_and_log_visual_features(
        args.video_path,
        sample_rate=args.sample_rate,
        log_file=args.output
    )
    
    if success:
        print("\n" + "="*80)
        print("✓ EXTRACTION COMPLETE")
        print("="*80)
        print(f"Log file saved to: {args.output}")
        print("\nYou can now open the log file to view:")
        print("  - Scene change detection")
        print("  - Motion intensity analysis")
        print("  - Brightness variance")
        print("  - Face detection results")
        print("  - Top viral clip candidates")
        print("="*80 + "\n")
    
    sys.exit(0 if success else 1)

