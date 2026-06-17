"""
VisionScan — Video Ingestion Worker  (Goal 2: new schema)
=========================================================
Reads a video file frame-by-frame:
  1. Samples at ~2 fps (configurable)
  2. Saves full-frame thumbnail  → frame_path
  3. Runs YOLO detection
  4. For each detection:
       - Saves cropped object image  → crop_path
       - Extracts HSV dominant colour → attributes_json
       - Extracts OSNet body embedding (persons)  → body_embedding BLOB
  5. Bulk-inserts rows into detected_instances via bulk_insert_instances()
Runs in a daemon background thread — never blocks the Flask server.
"""

import os
import sys
import json
import time
import threading
import traceback
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent.parent / "Security-Entry---Exit-Management-System-main"
for _p in [str(_ROOT), str(_ROOT / "src")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from visionscan.db import (
    update_footage, bulk_insert_instances, get_db
)
# backward-compat alias used by app.py
from visionscan.db import update_job  # noqa: F401

THUMBS_DIR = Path(__file__).parent.parent / "thumbs"
CROPS_DIR  = Path(__file__).parent.parent / "thumbs" / "crops"
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
CROPS_DIR.mkdir(parents=True, exist_ok=True)

# ── Shared singleton models (loaded once, reused across jobs) ─────────────────
_MODEL_LOCK  = threading.Lock()
_YOLO_MODEL  = None
_OSNET_MODEL = None


def _load_models():
    global _YOLO_MODEL, _OSNET_MODEL
    with _MODEL_LOCK:
        if _YOLO_MODEL is None:
            try:
                from ultralytics import YOLO
                mp = str(_ROOT / "yolo26n-pose.pt")
                if not os.path.exists(mp):
                    mp = "yolov8n.pt"
                _YOLO_MODEL = YOLO(mp)
                print("[Ingest] YOLO loaded:", mp)
            except Exception as e:
                print("[Ingest] YOLO load error:", e)

        if _OSNET_MODEL is None:
            try:
                from features.osnet_extractor import OSNetExtractor
                _OSNET_MODEL = OSNetExtractor(device="cpu")
                print("[Ingest] OSNet loaded")
            except Exception as e:
                print("[Ingest] OSNet unavailable (colour-only mode):", e)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _emb_to_bytes(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()


def _dominant_color(crop: np.ndarray) -> str:
    if crop is None or crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = float(hsv[:, :, 0].mean())
    s = float(hsv[:, :, 1].mean())
    v = float(hsv[:, :, 2].mean())
    if s < 30:
        return "white" if v > 180 else ("gray" if v > 80 else "black")
    if h < 15 or h > 165: return "red"
    if h < 30:  return "orange"
    if h < 45:  return "yellow"
    if h < 75:  return "green"
    if h < 130: return "blue"
    if h < 155: return "purple"
    return "pink"


# COCO class index → VisionScan object_type label
COCO_NAMES = {
    0: "person",    1: "bicycle",   2: "car",         3: "motorcycle",
    4: "airplane",  5: "bus",       6: "train",       7: "truck",
    8: "boat",      9: "traffic light", 10: "fire hydrant",
    11: "stop sign", 16: "dog",     17: "horse",
    24: "backpack", 25: "umbrella", 26: "handbag",    27: "tie",
    28: "suitcase", 32: "sports ball",
    39: "bottle",   41: "cup",      43: "knife",
    56: "chair",    57: "couch",    59: "bed",
    62: "tv",       63: "laptop",   64: "mouse",      67: "cell phone",
    73: "book",     74: "clock",    76: "scissors",
}


def _sample_interval(fps: float, target_fps: float = 2.0) -> int:
    return max(1, int(fps / max(0.1, target_fps)))


# ── Main ingest ───────────────────────────────────────────────────────────────

def ingest_video(footage_id: int, video_path: str, camera_id: str = "CAM-1"):
    """Entry point — call from a background thread."""
    try:
        _load_models()
        _run_ingest(footage_id, video_path, camera_id)
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[Ingest] footage {footage_id} FAILED: {exc}\n{tb}")
        update_footage(footage_id,
                       status="failed",
                       error_msg=str(exc)[:500],
                       finished_at=datetime.utcnow().isoformat())


def _run_ingest(footage_id: int, video_path: str, camera_id: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration     = total_frames / fps

    update_footage(footage_id,
                   status="processing",
                   fps=round(fps, 2),
                   total_frames=total_frames,
                   duration_seconds=round(duration, 2))

    interval  = _sample_interval(fps, target_fps=2.0)
    frame_num = 0
    sampled   = 0

    print(f"[Ingest] footage={footage_id}  total={total_frames}  fps={fps:.1f}"
          f"  interval={interval}  path={video_path}")

    BATCH_SIZE = 50          # bulk-insert every N sampled frames
    batch: list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        if frame_num % interval != 0:
            continue

        ts_sec = frame_num / fps

        # ── Full-frame thumbnail ──────────────────────────────────────────────
        thumb_name = f"f{footage_id}_{frame_num:07d}.jpg"
        frame_path = str(THUMBS_DIR / thumb_name)
        thumb = cv2.resize(frame, (320, 180))
        cv2.imwrite(frame_path, thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])

        # ── YOLO detection ────────────────────────────────────────────────────
        if _YOLO_MODEL is not None:
            try:
                results = _YOLO_MODEL(frame, verbose=False, conf=0.35)
                for r in results:
                    if r.boxes is None:
                        continue
                    # Build model-name lookup (handles custom models too)
                    model_names = getattr(r, "names", {}) or {}
                    for box in r.boxes:
                        cls_idx   = int(box.cls[0])
                        obj_type  = COCO_NAMES.get(
                            cls_idx, model_names.get(cls_idx, f"cls{cls_idx}")
                        )
                        conf      = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        bbox_json = json.dumps([x1, y1, x2, y2])

                        # Crop
                        crop = frame[
                            max(0, y1): min(frame.shape[0], y2),
                            max(0, x1): min(frame.shape[1], x2),
                        ]
                        dom_color = _dominant_color(crop)

                        attrs = {
                            "dominant_color": dom_color,
                            "camera_id": camera_id,
                            "width": x2 - x1,
                            "height": y2 - y1,
                        }

                        # Save crop for persons (and vehicles, backpacks)
                        crop_path = None
                        SAVE_TYPES = {
                            "person", "car", "truck", "bus", "motorcycle",
                            "bicycle", "backpack", "handbag", "suitcase",
                        }
                        if obj_type in SAVE_TYPES and crop.size > 0:
                            cname     = f"f{footage_id}_{frame_num}_{cls_idx}_{x1}.jpg"
                            crop_path = str(CROPS_DIR / cname)
                            cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

                        # OSNet body embedding (persons only)
                        body_emb_bytes = None
                        if obj_type == "person" and _OSNET_MODEL is not None and crop.size > 0:
                            try:
                                bw, bh = x2 - x1, y2 - y1
                                emb = _OSNET_MODEL.extract_features(frame, (x1, y1, bw, bh))
                                if emb is not None:
                                    body_emb_bytes = _emb_to_bytes(emb)
                            except Exception:
                                pass

                        batch.append({
                            "footage_id":        footage_id,
                            "frame_num":         frame_num,
                            "timestamp_seconds": round(ts_sec, 4),
                            "camera_id":         camera_id,
                            "object_type":       obj_type,
                            "confidence":        round(conf, 4),
                            "bbox":              bbox_json,
                            "crop_path":         crop_path,
                            "frame_path":        frame_path,
                            "face_embedding":    None,        # InsightFace — future
                            "body_embedding":    body_emb_bytes,
                            "clip_embedding":    None,        # CLIP — future
                            "attributes_json":   json.dumps(attrs),
                        })
            except Exception as e:
                print(f"[Ingest] detection error frame {frame_num}: {e}")

        sampled += 1

        # ── Batch flush ───────────────────────────────────────────────────────
        if len(batch) >= BATCH_SIZE:
            bulk_insert_instances(batch)
            batch.clear()

        # ── Progress update every 20 sampled frames ───────────────────────────
        if sampled % 20 == 0:
            progress = min(99.0, (frame_num / total_frames) * 100)
            update_footage(footage_id,
                           progress=round(progress, 1),
                           processed_frames=sampled)

    # Flush remaining
    if batch:
        bulk_insert_instances(batch)

    cap.release()
    update_footage(footage_id,
                   status="completed",
                   progress=100.0,
                   processed_frames=sampled,
                   finished_at=datetime.utcnow().isoformat())
    print(f"[Ingest] footage={footage_id} done  sampled={sampled}")


# ── Thread launcher ───────────────────────────────────────────────────────────

def start_ingest_thread(footage_id: int, video_path: str, camera_id: str = "CAM-1"):
    t = threading.Thread(
        target=ingest_video,
        args=(footage_id, video_path, camera_id),
        daemon=True,
        name=f"ingest-{footage_id}",
    )
    t.start()
    return t
