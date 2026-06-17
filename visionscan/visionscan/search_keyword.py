"""
VisionScan — Keyword / Natural Language Search  (Goal 2: new schema)
====================================================================
Maps user keywords → object_type values + colour from attributes_json
and queries detected_instances directly.

Examples
--------
  "white van"          → object_type IN (car,truck,bus) + dominant_color=white
  "man with red jacket"→ object_type=person + dominant_color=red
  "black backpack"     → object_type=backpack + dominant_color=black
  "motorcycle"         → object_type=motorcycle
"""

import json
import re
from visionscan.db import get_db, log_search

# ── Colour vocabulary ─────────────────────────────────────────────────────────
COLORS = {
    "red", "orange", "yellow", "green", "blue", "purple", "pink",
    "white", "black", "gray", "grey", "brown", "silver", "golden", "gold",
}

COLOR_ALIAS = {
    "grey":   "gray",
    "silver": "gray",
    "golden": "yellow",
    "gold":   "yellow",
    "brown":  "orange",
}

# ── Keyword → object_type mapping ────────────────────────────────────────────
KEYWORD_TO_TYPE = {
    # Vehicles
    "car":        ["car"],
    "vehicle":    ["car", "truck", "bus", "motorcycle"],
    "van":        ["car", "truck"],
    "truck":      ["truck"],
    "lorry":      ["truck"],
    "bus":        ["bus"],
    "motorcycle": ["motorcycle"],
    "motorbike":  ["motorcycle"],
    "bike":       ["bicycle", "motorcycle"],
    "bicycle":    ["bicycle"],
    "boat":       ["boat"],
    "plane":      ["airplane"],
    "train":      ["train"],
    # People
    "person":     ["person"],
    "man":        ["person"],
    "woman":      ["person"],
    "child":      ["person"],
    "kid":        ["person"],
    "people":     ["person"],
    "suspect":    ["person"],
    "individual": ["person"],
    "pedestrian": ["person"],
    # Accessories / objects
    "backpack":   ["backpack"],
    "bag":        ["backpack", "handbag", "suitcase"],
    "handbag":    ["handbag"],
    "purse":      ["handbag"],
    "suitcase":   ["suitcase"],
    "luggage":    ["suitcase"],
    "umbrella":   ["umbrella"],
    "helmet":     ["person"],
    "phone":      ["cell phone"],
    "mobile":     ["cell phone"],
    "laptop":     ["laptop"],
    "knife":      ["knife"],
    "weapon":     ["knife"],
    "bottle":     ["bottle"],
    "cup":        ["cup"],
    "chair":      ["chair"],
    "bench":      ["bench"],
    "dog":        ["dog"],
    "cat":        ["cat"],
    # Clothing keywords → person
    "uniform":    ["person"],
    "jacket":     ["person"],
    "shirt":      ["person"],
    "hoodie":     ["person"],
    "vest":       ["person"],
    "coat":       ["person"],
    "hat":        ["person"],
    "cap":        ["person"],
}


def _extract_colors(text: str) -> list:
    words = re.findall(r"\w+", text.lower())
    found = set()
    for w in words:
        n = COLOR_ALIAS.get(w, w)
        if n in COLORS:
            found.add(n)
    return list(found)


def _extract_types(text: str) -> list:
    words  = re.findall(r"\w+", text.lower())
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    types   = set()
    for phrase in bigrams + words:
        if phrase in KEYWORD_TO_TYPE:
            types.update(KEYWORD_TO_TYPE[phrase])
    return list(types) if types else ["person"]


def _fmt_ts(sec: float) -> str:
    sec = int(max(0, sec))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def search_by_keyword(
    keyword: str,
    footage_ids=None,      # list[int] | None
    top_k: int = 200,
):
    """
    Query detected_instances for objects matching the keyword.
    Returns dict with 'results', 'total', 'query', 'matched_classes', 'matched_colors'.
    """
    kw = keyword.strip().lower()
    if not kw:
        return {"results": [], "total": 0, "query": keyword}

    target_types  = _extract_types(kw)
    target_colors = _extract_colors(kw)

    conn = get_db()
    ph_types = ",".join("?" * len(target_types))
    params: list = list(target_types)

    sql = f"""
        SELECT
            di.id              AS instance_id,
            di.footage_id,
            di.frame_num,
            di.timestamp_seconds,
            di.object_type,
            di.confidence,
            di.bbox,
            di.crop_path,
            di.frame_path,
            di.attributes_json,
            ff.filename,
            ff.camera_id       AS footage_cam,
            di.camera_id       AS cam_id
        FROM detected_instances di
        JOIN footage_files ff ON ff.id = di.footage_id
        WHERE ff.status = 'completed'
          AND di.object_type IN ({ph_types})
    """

    if footage_ids:
        ph_fids = ",".join("?" * len(footage_ids))
        sql += f" AND di.footage_id IN ({ph_fids})"
        params += list(footage_ids)

    sql += " ORDER BY di.timestamp_seconds ASC"

    rows = conn.execute(sql, params).fetchall()
    conn.close()

    results = []
    for row in rows:
        attrs = {}
        if row["attributes_json"]:
            try:
                attrs = json.loads(row["attributes_json"])
            except Exception:
                pass

        # Colour filter (applied in Python for flexibility)
        if target_colors:
            dom = COLOR_ALIAS.get(attrs.get("dominant_color", ""),
                                  attrs.get("dominant_color", ""))
            if dom not in target_colors:
                continue

        bbox = []
        if row["bbox"]:
            try:
                bbox = json.loads(row["bbox"])
            except Exception:
                pass

        results.append({
            "instance_id":    row["instance_id"],
            "footage_id":     row["footage_id"],
            "job_id":         row["footage_id"],   # compat alias
            "job_name":       row["filename"],
            "filename":       row["filename"],
            "camera_id":      row["cam_id"] or row["footage_cam"] or "CAM-1",
            "frame_num":      row["frame_num"],
            "timestamp_sec":  round(row["timestamp_seconds"], 2),
            "timestamp_fmt":  _fmt_ts(row["timestamp_seconds"]),
            "cls_name":       row["object_type"],
            "confidence":     round(row["confidence"] or 0, 3),
            "thumb_path":     row["frame_path"],
            "crop_path":      row["crop_path"],
            "bbox":           bbox,
            "dominant_color": attrs.get("dominant_color", ""),
            "matched_keyword": keyword,
        })

    # Deduplicate: keep one result per (footage_id, frame_num) pair
    seen: dict = {}
    deduped: list = []
    for r in results:
        key = (r["footage_id"], r["frame_num"])
        if key not in seen:
            seen[key] = True
            deduped.append(r)

    deduped = deduped[:top_k]
    log_search("keyword", keyword, footage_ids or [], len(deduped))

    return {
        "results":        deduped,
        "total":          len(deduped),
        "query":          keyword,
        "matched_classes": target_types,
        "matched_colors":  target_colors,
    }
