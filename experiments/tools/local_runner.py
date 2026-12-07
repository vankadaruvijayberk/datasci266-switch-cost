import json, sys, os
nb = json.load(open(sys.argv[1])); sim = sys.argv[2]; job = json.loads(sys.argv[3])
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
g = {}
exec(cells[0], g)
g['DRIVE_ROOT'] = f'{sim}/cs-mech'; g['QUEUE'] = f'{sim}/cs-mech/queue'; g['NOTEBOOK_DIR'] = f'{sim}/Colab Notebooks'
for sub in ['pending', 'running', 'done', 'failed', 'logs', 'executed']:
    os.makedirs(f"{g['QUEUE']}/{sub}", exist_ok=True)
g['gpu_info'] = lambda: 'no GPU (local test)'; g['HF_TOKEN_OK'] = False; g['FORWARDED'] = {}
exec(cells[2], g); exec(cells[3], g)
os.environ['CSM_ROOT'] = g['DRIVE_ROOT']; os.environ['CSM_WORK'] = f'{sim}/work'
jp = f"{g['QUEUE']}/running/{job['job_id']}.json"
job['runner_id'] = g['RUNNER_ID']; g['write_json'](jp, job)
res = g['run_job'](jp, job)
g['write_json'](f"{g['QUEUE']}/{'done' if res['status']=='done' else 'failed'}/{job['job_id']}.json", res)
print('STATUS', res['status'], '|', res['reason'], '|', res.get('duration_s'), 's')
print('outputs:', len(res.get('outputs', [])), 'files; reports:', list(res.get('reports', {}).keys()))
if res['status'] != 'done':
    print(res.get('log_tail', '')[-3500:])
