"""Builds the Colab job runner notebook."""
import json, sys

MD0 = """# CS-MECH Colab job runner

Runtime > Run all. Polls `cs-mech/queue/pending/` on Drive and runs each job notebook. Create `queue/STOP` to stop.
"""

C1 = """import os, sys, json, time, glob, shutil, subprocess, datetime, socket, re, traceback

DRIVE_ROOT   = '/content/drive/MyDrive/cs-mech'
QUEUE        = f'{DRIVE_ROOT}/queue'
NOTEBOOK_DIR = '/content/drive/MyDrive/Colab Notebooks'
POLL_SECONDS = 60
DEFAULT_MAX_HOURS = 6.0
RETRY_ON_KERNEL_RESTART = 1
HEARTBEAT_SECONDS = 300
STALE_SECONDS = 3 * HEARTBEAT_SECONDS + 120
RUNNER_ID = f"{socket.gethostname()}-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
print('runner', RUNNER_ID)
"""

C2 = """from google.colab import drive
drive.mount('/content/drive', force_remount=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'papermill>=2.6', 'nbformat', 'nbconvert', 'ipykernel'], check=True)
for sub in ['pending', 'running', 'done', 'failed', 'logs', 'executed']:
    os.makedirs(f'{QUEUE}/{sub}', exist_ok=True)

SECRET_NAMES = ['HF_TOKEN']
FORWARDED = {}
try:
    from google.colab import userdata
except Exception as e:
    userdata = None; print('Colab secrets unavailable:', e)
for name in SECRET_NAMES:
    val = None
    if userdata is not None:
        try: val = userdata.get(name)
        except Exception: val = None
    if val:
        os.environ[name] = val
        FORWARDED[name] = True
    else:
        FORWARDED[name] = False
if FORWARDED['HF_TOKEN']:
    os.environ['HUGGING_FACE_HUB_TOKEN'] = os.environ['HF_TOKEN']
    try:
        from huggingface_hub import login
        login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)
    except Exception as e:
        print('huggingface_hub login skipped:', e)
HF_TOKEN_OK = FORWARDED['HF_TOKEN']
print('secrets forwarded to jobs:', FORWARDED)

def gpu_info():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or 'no GPU'
    except Exception as e:
        return f'nvidia-smi unavailable: {e}'

print('GPU:', gpu_info())
print('queue:', QUEUE)
"""

C3 = r"""def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)

def heartbeat(state, extra=None):
    hb = {'runner_id': RUNNER_ID, 'time': utcnow(), 'state': state, 'gpu': gpu_info()}
    if extra:
        hb.update(extra)
    write_json(f'{QUEUE}/heartbeat_{RUNNER_ID}.json', hb)

def kill_group(proc):
    import signal
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try: proc.kill()
        except Exception: pass

def control_file(name):
    return os.path.exists(f'{QUEUE}/{name}')

def owner_alive(runner_id):
    if not runner_id or runner_id == RUNNER_ID:
        return runner_id == RUNNER_ID
    p = f'{QUEUE}/heartbeat_{runner_id}.json'
    try:
        hb = json.load(open(p))
        t = datetime.datetime.strptime(hb['time'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
        age = (datetime.datetime.now(datetime.timezone.utc) - t).total_seconds()
        return hb.get('state') not in ('stopped',) and age < STALE_SECONDS
    except Exception:
        return False

def recover_running():
    for p in sorted(glob.glob(f'{QUEUE}/running/*.json')):
        try:
            job = json.load(open(p))
        except Exception:
            job = {}
        owner = job.get('runner_id')
        if owner == RUNNER_ID:
            continue
        if owner_alive(owner):
            print('left alone (owner alive):', os.path.basename(p), owner)
            continue
        job['recovered_at'] = utcnow()
        job['recovered_from'] = owner
        job.pop('runner_id', None); job.pop('started_at', None)
        write_json(f"{QUEUE}/pending/{os.path.basename(p)}", job)
        os.remove(p)
        print('recovered', os.path.basename(p))

def claim_held(job_path):
    try:
        return json.load(open(job_path)).get('runner_id') == RUNNER_ID
    except Exception:
        return False

def next_job():
    files = glob.glob(f'{QUEUE}/pending/*.json')
    jobs = []
    for p in files:
        try:
            j = json.load(open(p))
        except Exception as e:
            print('unreadable job file, skipping', p, e)
            continue
        if j.get('gpu_required', True) and 'no GPU' in gpu_info():
            continue
        jobs.append((int(j.get('priority', 100)), os.path.basename(p), p, j))
    if not jobs:
        return None
    jobs.sort()
    _, name, p, j = jobs[0]
    j['runner_id'] = RUNNER_ID
    j['started_at'] = utcnow()
    dst = f'{QUEUE}/running/{name}'
    write_json(dst, j)
    os.remove(p)
    return dst, j

def inject_parameters(src_nb_path, params, out_path):
    nb = nbf.read(src_nb_path, as_version=4)
    keys = set(params) | {'STUB', 'TAGS', 'CONFIG'}
    first_assign = {}
    for i, c in enumerate(nb.cells):
        if c.cell_type != 'code':
            continue
        for k in keys:
            if k not in first_assign and re.search(r'^' + re.escape(k) + r'\s*=', c.source, re.M):
                first_assign[k] = i
    idx = max(first_assign.values()) if first_assign else None
    lines = ['# --- runner overrides (injected) ---']
    for k, v in params.items():
        lines.append(f'{k} = {v!r}')
    lines.append("print('runner overrides:', " + repr(params) + ')')
    cell = nbf.v4.new_code_cell('\n'.join(lines))
    if idx is None:
        first_code = next((i for i, c in enumerate(nb.cells) if c.cell_type == 'code'), 0)
        nb.cells.insert(first_code + 1, cell)
    else:
        nb.cells.insert(idx + 1, cell)
    nbf.write(nb, out_path)
    return idx

def resolve_notebook(nb_rel):
    import gzip, hashlib
    cands = [nb_rel] if os.path.isabs(nb_rel) else [os.path.join(NOTEBOOK_DIR, nb_rel), os.path.join(DRIVE_ROOT, nb_rel)]
    for c in cands:
        gz = c + '.gz'
        parts = sorted(glob.glob(gz + '.part*'))
        if parts and (not os.path.exists(gz) or max(os.path.getmtime(p) for p in parts) > os.path.getmtime(gz) + 1):
            with open(gz + '.tmp', 'wb') as out:
                for p in parts:
                    out.write(open(p, 'rb').read())
            os.replace(gz + '.tmp', gz)
            print('joined', len(parts), 'parts into', os.path.basename(gz))
        if os.path.exists(gz) and (not os.path.exists(c) or os.path.getmtime(gz) > os.path.getmtime(c) + 1):
            data = gzip.open(gz, 'rb').read()
            with open(c + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(c + '.tmp', c)
            print('extracted', os.path.basename(gz), 'md5', hashlib.md5(data).hexdigest())
        if os.path.exists(c):
            return c
    return cands[0]

def file_md5(path):
    import hashlib
    try:
        with open(path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return None

def tail(path, n=80):
    try:
        with open(path, errors='replace') as f:
            lines = f.readlines()
        return ''.join(lines[-n:])
    except Exception as e:
        return f'<no log: {e}>'

def collect_outputs(output_dir, since_ts):
    out = []
    if not output_dir or not os.path.isdir(output_dir):
        return out
    for root, _, files in os.walk(output_dir):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_mtime >= since_ts - 5:
                out.append({'path': os.path.relpath(p, DRIVE_ROOT), 'bytes': st.st_size,
                            'mtime': datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')})
    return sorted(out, key=lambda d: d['path'])

def report_heads(output_dir, n_lines=60):
    heads = {}
    if not output_dir or not os.path.isdir(output_dir):
        return heads
    for p in sorted(glob.glob(f'{output_dir}/report_*.txt')):
        try:
            with open(p, errors='replace') as f:
                heads[os.path.basename(p)] = ''.join(f.readlines()[:n_lines])
        except Exception as e:
            heads[os.path.basename(p)] = f'<unreadable: {e}>'
    return heads

import nbformat as nbf
print('helpers ready')
"""

C4 = r"""def run_job(job_path, job):
    job_id = job.get('job_id') or os.path.splitext(os.path.basename(job_path))[0]
    nb_rel = job['notebook']
    nb_src = resolve_notebook(nb_rel)
    params = dict(job.get('parameters', {}))
    params.setdefault('HEADLESS', True)
    max_hours = float(job.get('max_hours', DEFAULT_MAX_HOURS))
    output_dir = job.get('output_dir')
    if output_dir and not os.path.isabs(output_dir):
        output_dir = os.path.join(DRIVE_ROOT, output_dir)
    log_path = f'{QUEUE}/logs/{job_id}.log'
    exec_path = f'{QUEUE}/executed/{job_id}.ipynb'
    work_nb = f'/content/{job_id}.injected.ipynb'
    t0 = time.time()
    result = {'job_id': job_id, 'notebook': nb_src, 'notebook_md5': file_md5(nb_src), 'parameters': params,
              'runner_id': RUNNER_ID, 'hf_token_forwarded': HF_TOKEN_OK, 'secrets_forwarded': FORWARDED,
              'started_at': utcnow(), 'gpu': gpu_info(), 'attempts': []}
    if not os.path.exists(nb_src):
        result.update(status='failed', reason=f'notebook not found: {nb_src}', finished_at=utcnow())
        return result
    attempts = 1 + RETRY_ON_KERNEL_RESTART
    status, reason = 'failed', 'unknown'
    for attempt in range(1, attempts + 1):
        inject_parameters(nb_src, params, work_nb)
        cmd = [sys.executable, '-m', 'papermill', work_nb, exec_path, '--log-output', '--no-progress-bar',
               '--kernel', 'python3', '--cwd', '/content', '--execution-timeout', str(int(max_hours * 3600))]
        heartbeat('running', {'job_id': job_id, 'attempt': attempt})
        with open(log_path, 'a') as logf:
            logf.write(f'\n===== attempt {attempt} {utcnow()} runner {RUNNER_ID} =====\n')
            logf.flush()
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            deadline = t0 + max_hours * 3600
            last_hb = time.time()
            while proc.poll() is None:
                time.sleep(15)
                if time.time() - last_hb > HEARTBEAT_SECONDS:
                    heartbeat('running', {'job_id': job_id, 'attempt': attempt, 'elapsed_s': int(time.time() - t0)})
                    last_hb = time.time()
                    if not claim_held(job_path):
                        kill_group(proc)
                        logf.write(f'\n===== killed: claim lost to another runner ({RUNNER_ID}) =====\n')
                        status, reason = 'failed', 'claim lost to another runner'
                        break
                if time.time() > deadline:
                    kill_group(proc)
                    logf.write(f'\n===== killed: exceeded max_hours={max_hours} =====\n')
                    status, reason = 'failed', f'timeout after {max_hours} h'
                    break
                if control_file('STOP'):
                    kill_group(proc)
                    logf.write('\n===== killed: STOP file present =====\n')
                    status, reason = 'failed', 'stopped by STOP file'
                    break
        rc = proc.returncode
        log_tail = tail(log_path, 120)
        result['attempts'].append({'attempt': attempt, 'returncode': rc, 'finished_at': utcnow()})
        if reason in ('stopped by STOP file', 'claim lost to another runner') or reason.startswith('timeout'):
            break
        m = re.search(r'RUNNER_STATUS:\s*(done|failed)(.*)', log_tail)
        if rc == 0:
            status = 'done'
            reason = (m.group(2).strip() if m else '') or 'exit 0'
            break
        kernel_died = ('Kernel died' in log_tail) or ('DeadKernelError' in log_tail) or ('kernel has died' in log_tail.lower())
        if kernel_died and attempt < attempts:
            with open(log_path, 'a') as logf:
                logf.write('\n===== kernel died (library pin restart expected); retrying once =====\n')
            continue
        status = 'failed'
        reason = (m.group(2).strip() if (m and m.group(1) == 'failed') else '') or f'papermill exit {rc}'
        break
    result.update(status=status, reason=reason, finished_at=utcnow(), duration_s=int(time.time() - t0),
                  log=os.path.relpath(log_path, DRIVE_ROOT), executed_notebook=os.path.relpath(exec_path, DRIVE_ROOT),
                  log_tail=tail(log_path, 60), outputs=collect_outputs(output_dir, t0), reports=report_heads(output_dir))
    return result

print('run_job ready')
"""

C5 = r"""recover_running()
heartbeat('idle')
n_done = 0
while True:
    if control_file('STOP'):
        heartbeat('stopped'); print('STOP file present, exiting'); break
    if control_file('PAUSE'):
        heartbeat('paused'); time.sleep(POLL_SECONDS); continue
    claimed = next_job()
    if claimed is None:
        heartbeat('idle', {'jobs_done_this_session': n_done})
        time.sleep(POLL_SECONDS)
        continue
    job_path, job = claimed
    name = os.path.basename(job_path)
    print(f"[{utcnow()}] start {name}")
    try:
        result = run_job(job_path, job)
    except Exception as e:
        result = {'job_id': job.get('job_id', name), 'status': 'failed', 'reason': f'runner exception: {e}',
                  'traceback': traceback.format_exc(), 'runner_id': RUNNER_ID, 'finished_at': utcnow()}
    if result.get('reason') == 'claim lost to another runner':
        print(f"[{utcnow()}] {name}: claim lost to another runner; leaving the result to the new owner")
        continue
    result['job'] = job
    dest = 'done' if result.get('status') == 'done' else 'failed'
    write_json(f'{QUEUE}/{dest}/{name}', result)
    try:
        os.remove(job_path)
    except OSError:
        pass
    n_done += 1
    print(f"[{utcnow()}] {dest}: {name} ({result.get('reason')}) in {result.get('duration_s', '?')} s")
    with open(f'{QUEUE}/SUMMARY.md', 'a') as f:
        f.write(f"- {utcnow()} {dest.upper()} {result.get('job_id')} | {result.get('reason')} | {result.get('duration_s', '?')} s | gpu: {result.get('gpu', '')}\n")
"""

MD6 = """## Job file

```json
{"job_id": "E1_qwen15b", "notebook": "csm_E1_core.ipynb", "parameters": {"TAGS": ["qwen15b"]},
 "output_dir": "results/E1_core/v1/qwen15b", "priority": 10, "max_hours": 4, "gpu_required": true}
```
"""

def cell(t, s, i):
    c = {'cell_type': t, 'id': f'cs{i:02d}', 'metadata': {}, 'source': s.splitlines(keepends=True)}
    if t == 'code': c.update(execution_count=None, outputs=[])
    return c

nb = {'cells': [cell('markdown', MD0, 0), cell('code', C1, 1), cell('code', C2, 2), cell('code', C3, 3), cell('code', C4, 4),
                cell('code', C5, 5), cell('markdown', MD6, 6)],
      'metadata': {'accelerator': 'GPU', 'colab': {'name': 'csmech_runner.ipynb', 'provenance': []},
                   'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
      'nbformat': 4, 'nbformat_minor': 5}
out = sys.argv[1] if len(sys.argv) > 1 else 'csmech_runner.ipynb'
json.dump(nb, open(out, 'w'), indent=1)
for c in nb['cells']:
    if c['cell_type'] == 'code': compile(''.join(c['source']), 'cell', 'exec')
print('wrote', out)
