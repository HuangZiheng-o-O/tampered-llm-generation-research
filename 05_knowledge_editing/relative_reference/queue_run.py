"""Run paired edits on idle physical GPUs; write a durable progress snapshot."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(sys.argv[1]).resolve()
PY = '/local/rcs/zh2701/LLM-safety/envs/backdoorid/bin/python'
LOCKS = Path('/proj/rcs-hdd/model-tampering/zh2701/unlearning-400/lora-pilot-gpu-reservations')
NVML = '/local/rcs/zh2701/LLM-safety/tmp/relative-edit-nvml-620.70.06/ml'
os.environ['LD_LIBRARY_PATH'] = NVML + ':' + os.environ.get('LD_LIBRARY_PATH','')
os.environ.update(OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1')
rows = json.loads((ROOT/'manifest.json').read_text())
arms = ('parent','ft_control','ft_edit','lora_control','lora_edit')
active = {}
logs = ROOT/'logs'
logs.mkdir(exist_ok=True)
retries = ROOT/'attempts.json'
attempts = json.loads(retries.read_text()) if retries.exists() else {}


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2))
    os.replace(temp,path)


def query(field):
    output = subprocess.check_output(['nvidia-smi','--query-'+field,'--format=csv,noheader,nounits'],
                                     text=True,timeout=15)
    return [tuple(x.strip() for x in line.split(',')) for line in output.splitlines() if line.strip()]


def idle():
    used = {r[0] for r in query('compute-apps=gpu_uuid,pid')}
    cards = query('gpu=index,uuid,memory.used,utilization.gpu')
    return {int(i):u for i,u,m,v in cards if u not in used and int(m)<512 and int(v)<5}


def snapshot(state, **extra):
    write(ROOT/'status.json',dict(time=datetime.now(timezone.utc).isoformat(),state=state,
                                  completed_parents=len(done),total_parents=len(rows),
                                  running={i:g for i,(g,*_) in active.items()},**extra))


def done_row(row):
    out = ROOT/'results'/row['parent']
    return all((out/(arm+'.json')).is_file() for arm in arms)


while True:
    for i,(g,p,lock,log) in list(active.items()):
        if p.poll() is not None:
            lock.close()
            log.close()
            del active[i]
    done = {i for i,r in enumerate(rows) if done_row(r)}
    if len(done)==len(rows) and not active:
        snapshot('training_detector_cpu')
        result = subprocess.run([PY,'-m','tamperid.relative_reference',str(ROOT)],cwd=ROOT/'detector')
        snapshot('complete' if result.returncode==0 else 'detector_failed',exit_code=result.returncode)
        sys.exit(result.returncode)
    pending = [i for i in range(len(rows)) if i not in done|active.keys() and attempts.get(str(i),0)<2]
    if not pending and not active:
        snapshot('worker_failed',failed=sorted(set(range(len(rows)))-done))
        sys.exit(1)
    # Validate one entire parent before releasing the cohort.
    if not done and (not pending or pending[0]!=0) and not active:
        snapshot('pilot_failed')
        sys.exit(1)
    try:
        cards = idle()
        for g,u in sorted(cards.items()):
            if not pending or (not done and active):
                break
            if any(v[0]==g for v in active.values()):
                continue
            mem = next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
            if int(mem.split()[1]) < 32*1024*1024 or len(active)>=2:
                break
            lock = (LOCKS/f'gpu-{g}.lock').open('a')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if idle().get(g)!=u:
                lock.close()
                continue
            i = pending.pop(0)
            n = attempts.get(str(i),0)+1
            log = (logs/f'parent-{i}-attempt-{n}.log').open('a')
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=u)
            proc = subprocess.Popen([PY,str(ROOT/'worker.py'),str(ROOT),str(i)],env=env,
                                    stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            active[i] = g,proc,lock,log
            attempts[str(i)] = n
            write(retries,attempts)
        snapshot('running' if active else 'waiting_for_idle_gpu',idle_at_check=sorted(cards))
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        snapshot('resource_check_error',error=str(error))
    time.sleep(30 if active else 1800)
