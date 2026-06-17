#!/usr/bin/env python3
"""
VisionScan — Smart CCTV Analysis System for Investigation
Flask web application — port 7000
"""

import os
import sys
import json
import uuid
import mimetypes
from pathlib import Path
from datetime import datetime

from flask import (
    Flask, render_template, request, jsonify, redirect, url_for,
    send_from_directory, send_file, Response, abort, session
)
from flask_cors import CORS

# ── Bootstrap paths ────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR))

from visionscan.db import init_db, create_job, list_jobs, get_job, update_job, get_stats
from visionscan.ingest import start_ingest_thread
from visionscan.search_image import search_by_image
from visionscan.search_keyword import search_by_keyword
from visionscan.export import export_csv, export_txt_report, trim_clip

UPLOADS_DIR = APP_DIR / "uploads"
THUMBS_DIR  = APP_DIR / "thumbs"
CLIPS_DIR   = APP_DIR / "clips"

for d in [UPLOADS_DIR, THUMBS_DIR, CLIPS_DIR, THUMBS_DIR / "crops"]:
    d.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
app.secret_key = "visionscan-secret-2026"
CORS(app)

# ── Init DB ────────────────────────────────────────────────────────────────────
init_db()


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _allowed_video(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_VIDEO_EXTS


def _allowed_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_IMAGE_EXTS


def _safe_filename(filename: str) -> str:
    """Make a safe filename with a UUID prefix to avoid collisions."""
    stem = Path(filename).stem[:40]
    suffix = Path(filename).suffix.lower()
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"{uuid.uuid4().hex[:8]}_{safe_stem}{suffix}"


# ─────────────────────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    jobs = list_jobs()
    stats = get_stats()
    return render_template("index.html", jobs=jobs, stats=stats)


@app.route("/results")
def results_page():
    return render_template("results.html")


@app.route("/report")
def report_page():
    return render_template("report.html")


# ─────────────────────────────────────────────────────────────────────────────
# API: Job Management
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload one or more CCTV video files and start ingestion jobs."""
    if "files" not in request.files:
        return jsonify({"error": "No files uploaded"}), 400

    files = request.files.getlist("files")
    camera_id = request.form.get("camera_id", "CAM-1").strip() or "CAM-1"
    job_ids = []

    for f in files:
        if not f.filename:
            continue
        if not _allowed_video(f.filename):
            continue

        safe_name = _safe_filename(f.filename)
        dest = UPLOADS_DIR / safe_name
        f.save(str(dest))

        job_id = create_job(
            name=f.filename,
            filename=f.filename,
            filepath=str(dest),
            camera_id=camera_id,
        )
        start_ingest_thread(job_id, str(dest), camera_id)
        job_ids.append(job_id)

    if not job_ids:
        return jsonify({"error": "No valid video files uploaded"}), 400

    return jsonify({"job_ids": job_ids, "message": f"Started {len(job_ids)} ingestion job(s)"})


@app.route("/api/jobs")
def api_jobs():
    jobs = list_jobs()
    return jsonify(jobs)


@app.route("/api/jobs/<int:job_id>")
def api_job_status(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/jobs/<int:job_id>/delete", methods=["POST"])
def api_delete_job(job_id):
    from visionscan.db import delete_footage
    delete_footage(job_id)
    return jsonify({"success": True})


@app.route("/api/stats")
def api_stats():
    # get_stats() already includes jobs_done and jobs_running
    return jsonify(get_stats())


# ─────────────────────────────────────────────────────────────────────────────
# API: Search
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/search/image", methods=["POST"])
def api_search_image():
    """Upload reference image and search across indexed footage."""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img_file = request.files["image"]
    if not img_file.filename or not _allowed_image(img_file.filename):
        return jsonify({"error": "Invalid image file"}), 400

    job_ids_raw = request.form.get("job_ids", "")
    top_k = int(request.form.get("top_k", 50))
    threshold = float(request.form.get("threshold", 0.30))

    try:
        job_ids = [int(x) for x in job_ids_raw.split(",") if x.strip().isdigit()]
    except Exception:
        job_ids = []

    safe_name = _safe_filename(img_file.filename)
    img_path = UPLOADS_DIR / safe_name
    img_file.save(str(img_path))

    result = search_by_image(str(img_path), job_ids or None, top_k=top_k, threshold=threshold)
    result["query_image_name"] = img_file.filename
    return jsonify(result)


@app.route("/api/search/keyword", methods=["POST"])
def api_search_keyword():
    """Search by natural-language keyword."""
    data = request.get_json(silent=True) or {}
    keyword = data.get("keyword", "").strip()
    job_ids = data.get("job_ids", [])
    top_k = int(data.get("top_k", 100))

    if not keyword:
        return jsonify({"error": "keyword is required"}), 400

    result = search_by_keyword(keyword, job_ids or None, top_k=top_k)
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────────────
# API: Export
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/export/csv", methods=["POST"])
def api_export_csv():
    data = request.get_json(silent=True) or {}
    results = data.get("results", [])
    query = data.get("query", "search")
    csv_content = export_csv(results, query)
    filename = f"visionscan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/api/export/report", methods=["POST"])
def api_export_report():
    data = request.get_json(silent=True) or {}
    results = data.get("results", [])
    query = data.get("query", "search")
    search_type = data.get("search_type", "keyword")
    report_text = export_txt_report(results, query, search_type)
    filename = f"visionscan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    return Response(
        report_text,
        mimetype="text/plain",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.route("/api/export/clip", methods=["POST"])
def api_export_clip():
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id")
    timestamp_sec = float(data.get("timestamp_sec", 0))
    frame_num = int(data.get("frame_num", 0))
    context_sec = float(data.get("context_sec", 10))

    if not job_id:
        return jsonify({"error": "job_id required"}), 400

    job = get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    video_path = job["filepath"]
    if not os.path.exists(video_path):
        return jsonify({"error": "Video file not found on disk"}), 404

    result = trim_clip(video_path, timestamp_sec, job_id, frame_num, context_sec)
    if "error" in result:
        return jsonify(result), 500

    clip_name = result["clip_name"]
    return jsonify({"clip_url": f"/clips/{clip_name}", "clip_name": clip_name})


# ─────────────────────────────────────────────────────────────────────────────
# Static file serving
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/thumbs/<path:filename>")
def serve_thumb(filename):
    return send_from_directory(str(THUMBS_DIR), filename)


@app.route("/clips/<filename>")
def serve_clip(filename):
    return send_from_directory(str(CLIPS_DIR), filename)


@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(str(UPLOADS_DIR), filename)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 62)
    print("  VISIONSCAN -- Smart CCTV Analysis System")
    print("  http://localhost:7000")
    print("=" * 62)
    app.run(host="0.0.0.0", port=7000, debug=False, threaded=True)
