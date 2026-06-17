"""
VisionScan — Reference Image Search (Re-ID)  (Goal 2: new schema)
=================================================================
Upload a photo → extract OSNet body embedding →
cosine-similarity against detected_instances.body_embedding →
return top-K matching frames sorted by similarity desc.
"""

import sys
import os
import json
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).parent.parent.parent / "Security-Entry---Exit-Management-System-main"
for _p in [str(_ROOT), str(_ROOT / "src")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from visionscan.db import get_db, log_search

_OSNET = None


def _get_osnet():
    global _OSNET
    if _OSNET is None:
        try:
            from features.osnet_extractor import OSNetExtractor
            _OSNET = OSNetExtractor(device="cpu")
        except Exception as e:
            print(f"[Search-Image] OSNet unavailable: {e}")
    return _OSNET


def _bytes_to_emb(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _fmt_ts(sec: float) -> str:
    sec = int(max(0, sec))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def search_by_image(
    image_path: str,
    footage_ids=None,       # list[int] | None — restrict to specific files
    top_k: int = 50,
    threshold: float = 0.30,
):
    """
    Compare query image OSNet embedding against all stored body_embeddings.
    Returns dict with 'results' list sorted by similarity desc.
    """
    osnet = _get_osnet()
    if osnet is None:
        return {"error": "OSNet model not available.", "results": []}

    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"Cannot read image: {image_path}", "results": []}

    h, w = img.shape[:2]
    query_emb = osnet.extract_features(img, (0, 0, w, h))
    if query_emb is None:
        return {"error": "Could not extract features from query image.", "results": []}

    # ── Load all stored body embeddings from new schema ───────────────────────
    conn = get_db()
    sql = """
        SELECT
            di.id              AS instance_id,
            di.footage_id,
            di.frame_num,
            di.timestamp_seconds,
            di.camera_id       AS cam_id,
            di.object_type,
            di.confidence,
            di.bbox,
            di.crop_path,
            di.frame_path,
            di.body_embedding,
            di.attributes_json,
            ff.filename,
            ff.camera_id       AS footage_cam
        FROM detected_instances di
        JOIN footage_files ff ON ff.id = di.footage_id
        WHERE ff.status = 'completed'
          AND di.body_embedding IS NOT NULL
    """
    params: list = []
    if footage_ids:
        ph = ",".join("?" * len(footage_ids))
        sql += f" AND di.footage_id IN ({ph})"
        params = list(footage_ids)

    rows = conn.execute(sql, params).fetchall()
    conn.close()

    results = []
    for row in rows:
        try:
            stored = _bytes_to_emb(row["body_embedding"])
            sim    = _cosine(query_emb, stored)
            if sim < threshold:
                continue

            attrs = {}
            if row["attributes_json"]:
                try:
                    attrs = json.loads(row["attributes_json"])
                except Exception:
                    pass

            bbox = []
            if row["bbox"]:
                try:
                    bbox = json.loads(row["bbox"])
                except Exception:
                    pass

            results.append({
                "similarity":      round(sim, 4),
                "confidence_pct":  round(sim * 100, 1),
                "instance_id":     row["instance_id"],
                "footage_id":      row["footage_id"],
                "job_id":          row["footage_id"],   # compat alias
                "job_name":        row["filename"],
                "filename":        row["filename"],
                "camera_id":       row["cam_id"] or row["footage_cam"] or "CAM-1",
                "frame_num":       row["frame_num"],
                "timestamp_sec":   round(row["timestamp_seconds"], 2),
                "timestamp_fmt":   _fmt_ts(row["timestamp_seconds"]),
                "thumb_path":      row["frame_path"],
                "crop_path":       row["crop_path"],
                "bbox":            bbox,
                "cls_name":        row["object_type"],
                "dominant_color":  attrs.get("dominant_color", ""),
            })
        except Exception:
            continue

    results.sort(key=lambda x: x["similarity"], reverse=True)
    results = results[:top_k]

    log_search("image", os.path.basename(image_path), footage_ids or [], len(results))
    return {"results": results, "total": len(results), "query_image": image_path}
