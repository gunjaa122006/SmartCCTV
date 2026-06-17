"""
VisionScan — Export Module
- Trim video clips around matching frames (±context seconds)
- Generate CSV investigation report
- Generate simple text-based PDF report
"""

import os
import csv
import json
import io
from pathlib import Path
from datetime import datetime
import subprocess

CLIPS_DIR = Path(__file__).parent.parent / "clips"
CLIPS_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_ts(sec: float) -> str:
    sec = max(0, int(sec))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def export_csv(results: list, query: str) -> str:
    """Write results to a CSV string (for download)."""
    output = io.StringIO()
    fieldnames = [
        "rank", "job_name", "camera_id", "filename",
        "frame_num", "timestamp", "timestamp_sec",
        "cls_name", "confidence", "dominant_color",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for i, r in enumerate(results, 1):
        row = dict(r)
        row["rank"] = i
        row["timestamp"] = r.get("timestamp_fmt", _fmt_ts(r.get("timestamp_sec", 0)))
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return output.getvalue()


def export_txt_report(results: list, query: str, search_type: str) -> str:
    """Generate a plain-text investigation report."""
    lines = []
    lines.append("=" * 72)
    lines.append("  VISIONSCAN - INVESTIGATION REPORT")
    lines.append("=" * 72)
    lines.append(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Search Type: {search_type.upper()}")
    lines.append(f"  Query      : {query}")
    lines.append(f"  Total Hits : {len(results)}")
    lines.append("=" * 72)
    lines.append("")

    # Group by job
    by_job = {}
    for r in results:
        jn = r.get("job_name", "Unknown")
        by_job.setdefault(jn, []).append(r)

    for job_name, job_results in by_job.items():
        lines.append(f"  [VIDEO] {job_name}")
        lines.append(f"     Camera: {job_results[0].get('camera_id','?')} | File: {job_results[0].get('filename','?')}")
        lines.append(f"     Matches: {len(job_results)}")
        lines.append("")
        for r in job_results:
            ts = r.get("timestamp_fmt") or _fmt_ts(r.get("timestamp_sec", 0))
            frame = r.get("frame_num", "?")
            color = r.get("dominant_color", "")
            cls = r.get("cls_name", "")
            sim = r.get("similarity") or r.get("confidence", 0)
            lines.append(f"     [{ts}]  Frame {frame:>7}  |  {cls:<12}  |  Color: {color:<8}  |  Score: {sim:.3f}")

        lines.append("")

    lines.append("-" * 72)
    lines.append("  END OF REPORT")
    lines.append("-" * 72)
    return "\n".join(lines)


def trim_clip(video_path: str, timestamp_sec: float, job_id: int, frame_num: int,
              context_sec: float = 10.0) -> dict:
    """
    Use ffmpeg (if available) to extract a clip around the matching timestamp.
    Returns dict with clip_path or error.
    """
    start = max(0, timestamp_sec - context_sec)
    duration = context_sec * 2

    clip_name = f"clip_j{job_id}_f{frame_num}_{int(timestamp_sec)}.mp4"
    clip_path = str(CLIPS_DIR / clip_name)

    if os.path.exists(clip_path):
        return {"clip_path": clip_path, "clip_name": clip_name}

    # Try ffmpeg
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
        "-c:v", "libx264", "-crf", "28",
        "-c:a", "aac",
        "-loglevel", "error",
        clip_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        if result.returncode == 0 and os.path.exists(clip_path):
            return {"clip_path": clip_path, "clip_name": clip_name}
        else:
            err = result.stderr.decode("utf-8", errors="ignore")
            return {"error": f"ffmpeg failed: {err[:300]}"}
    except FileNotFoundError:
        # ffmpeg not installed — use opencv fallback
        return _trim_clip_opencv(video_path, start, duration, clip_path, clip_name)
    except subprocess.TimeoutExpired:
        return {"error": "Clip extraction timed out"}
    except Exception as e:
        return {"error": str(e)}


def _trim_clip_opencv(video_path, start_sec, duration, clip_path, clip_name):
    """Fallback clip extraction using OpenCV if ffmpeg is unavailable."""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        start_frame = int(start_sec * fps)
        end_frame = int((start_sec + duration) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(clip_path, fourcc, fps, (w, h))

        frame_idx = start_frame
        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()

        if os.path.exists(clip_path) and os.path.getsize(clip_path) > 1000:
            return {"clip_path": clip_path, "clip_name": clip_name}
        return {"error": "Clip file not created"}
    except Exception as e:
        return {"error": f"OpenCV clip extraction: {e}"}
