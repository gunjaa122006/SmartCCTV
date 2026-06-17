"""
Quick schema smoke-test: create DB, verify tables and indexes exist,
run a quick ingest on the sample video, then query detected_instances.
"""
import sys, time
sys.path.insert(0, '.')

from visionscan.db import (
    init_db, create_footage, get_footage, list_footage,
    get_stats, get_db
)
from visionscan.ingest import start_ingest_thread

print("=== Schema Smoke Test ===")

# 1. Init DB
init_db()

# 2. Verify tables exist
conn = get_db()
tables = [r[0] for r in conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
).fetchall()]
indexes = [r[0] for r in conn.execute(
    "SELECT name FROM sqlite_master WHERE type='index' ORDER BY name"
).fetchall()]
conn.close()

print("Tables  :", tables)
print("Indexes :", indexes)

# Assertions
assert "footage_files"      in tables,  "MISSING: footage_files"
assert "detected_instances" in tables,  "MISSING: detected_instances"
assert "searches"           in tables,  "MISSING: searches"
assert "idx_instances_type"    in indexes, "MISSING: idx_instances_type"
assert "idx_instances_footage" in indexes, "MISSING: idx_instances_footage"
print("[PASS] All required tables and indexes present")

# 3. Create a footage record
fid = create_footage("sample_cctv.mp4", "uploads/sample_cctv.mp4", "CAM-SMOKE")
print("Created footage_id:", fid)
assert get_footage(fid) is not None

# 4. Start ingestion
t = start_ingest_thread(fid, "uploads/sample_cctv.mp4", "CAM-SMOKE")
print("Ingest thread started, waiting up to 120 s...")

for i in range(120):
    time.sleep(1)
    f = get_footage(fid)
    pct = f["progress"]
    st  = f["status"]
    processed = f["processed_frames"]
    if i % 10 == 0 or st in ("completed", "failed"):
        print(f"  [{i+1:3d}s] status={st:<12} progress={pct:5.1f}%  frames={processed}")
    if st in ("completed", "failed"):
        break

# 5. Verify detected_instances were written
conn = get_db()
total_inst = conn.execute("SELECT COUNT(*) FROM detected_instances").fetchone()[0]
person_inst = conn.execute(
    "SELECT COUNT(*) FROM detected_instances WHERE object_type='person'"
).fetchone()[0]
has_body_emb = conn.execute(
    "SELECT COUNT(*) FROM detected_instances WHERE body_embedding IS NOT NULL"
).fetchone()[0]
# Verify bbox is JSON
sample_bbox = conn.execute(
    "SELECT bbox FROM detected_instances LIMIT 1"
).fetchone()
conn.close()

print()
print("=== Results ===")
print("total detected_instances :", total_inst)
print("persons                  :", person_inst)
print("with body_embedding      :", has_body_emb)
print("sample bbox              :", sample_bbox[0] if sample_bbox else "N/A")

import json
if sample_bbox:
    parsed = json.loads(sample_bbox[0])
    assert isinstance(parsed, list) and len(parsed) == 4, "bbox must be [x1,y1,x2,y2]"
    print("[PASS] bbox is valid JSON array [x1,y1,x2,y2]")

stats = get_stats()
print()
print("get_stats():", stats)
assert stats["total_jobs"] >= 1
assert stats["total_detections"] > 0
print("[PASS] All assertions passed - new schema working correctly!")
