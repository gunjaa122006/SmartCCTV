import sys, time
sys.path.insert(0, '.')

from visionscan.db import init_db, create_job, get_job, get_stats
from visionscan.ingest import start_ingest_thread

init_db()
job_id = create_job('sample_cctv.mp4', 'sample_cctv.mp4', 'uploads/sample_cctv.mp4', 'CAM-TEST')
print('Created job ID:', job_id)

t = start_ingest_thread(job_id, 'uploads/sample_cctv.mp4', 'CAM-TEST')
print('Ingest thread started. Waiting...')

for i in range(120):
    time.sleep(1)
    job = get_job(job_id)
    print(' [%ds] status=%s progress=%s%% frames=%s' % (i+1, job['status'], job['progress'], job['processed_frames']))
    if job['status'] in ('done', 'failed'):
        break

stats = get_stats()
print('Final stats:', stats)
