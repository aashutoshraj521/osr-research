"""Phase 1 local status and GitHub publication. No training entry point."""
from pathlib import Path
import datetime as dt
import json, os, sys, time, math, shutil, hashlib, subprocess, msvcrt
import psutil
import urllib.request
api='https://api.github.com/repos/aashutoshraj521/osr-research/issues/1'
def github(url,body=None):
    env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GCM_INTERACTIVE':'never'}
    proc=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\npath=aashutoshraj521/osr-research.git\n\n',capture_output=True,text=True,env=env,timeout=15)
    if proc.returncode: raise RuntimeError('Git credential helper unavailable')
    token=dict(line.split('=',1) for line in proc.stdout.splitlines() if '=' in line)['password']
    req=urllib.request.Request(url,headers={'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','User-Agent':'OSR-Research-Phase1','Content-Type':'application/json'},data=json.dumps({'body':body}).encode() if body else None)
    with urllib.request.urlopen(req,timeout=20) as response:
        return json.load(response)

base=Path('C:/OSR-Training/phase1-siglip2')
runs=base.parent/'runs'/'siglip2'/'repeat-1'
ids=[f'SIGLIP2-E{i}' for i in range(1,6)]
reports=base/'reports'
reports.mkdir(exist_ok=True)
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path, value):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as out:
        json.dump(value,out,allow_nan=False,indent=2)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp,path)

def snapshot():
    query=['nvidia-smi','-i','0','--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total','--format=csv,noheader,nounits']
    util,temp,vram,total=map(int,subprocess.check_output(query,text=True,timeout=15).strip().split(','))
    ram=psutil.virtual_memory()
    disk=shutil.disk_usage('C:/')
    return {'util_pct':util,'gpu_temp_c':temp,'vram_mib':vram,'vram_total_mib':total,
            'ram_used_gib':round((ram.total-ram.available)/2**30,2),'ram_free_gib':round(ram.available/2**30,2),
            'disk_used_gib':round(disk.used/2**30,2),'disk_free_gib':round(disk.free/2**30,2)}

def histories():
    history={}
    for path in sorted(base.glob('train-*.log')):
        with path.open(encoding='utf-8',errors='replace') as f:
            exp=None
            for line in f:
                if not line.startswith('{') or not line.endswith('\n'): continue
                try: row=json.loads(line)
                except ValueError: continue
                if row.get('profile') in ids: exp=row['profile']
                if exp and 'epoch' in row and 'global_step' in row:
                    history.setdefault(exp,{})[row['epoch']]=row
    return history

def status(event, detail, sample):
    hist=histories()
    completed=[e for e in ids if (runs/e/'final-model-registry.json').is_file()]
    current=next((e for e in ids if e not in completed),None)
    exp=detail if detail in ids else current
    rows=hist.get(exp,{})
    latest=rows[max(rows)] if rows else {}
    now=dt.datetime.now().astimezone().isoformat(timespec='seconds')
    phase='finetune' if latest else 'input verification or initialization'
    if event=='completed': phase='verified best checkpoint and registry'
    if event=='preparation': phase='awaiting manifest confirmation'
    if event in ('blocked','stopped','failed'): phase='paused'
    if not exp and event not in ('blocked','stopped','failed'): phase='evaluation or reporting'
    if event=='hourly' and detail=='evaluation':
        stage=base/'evaluation-progress.json'
        if stage.exists():
            progress=read(stage)
            detail=f"{progress['stage']} · {progress['approvals']}/240 operation approvals recorded"
        else:
            detail='Native SigLIP 2 evaluation'
    if event=='hourly' and detail=='training':
        state=read(base/'state.json')
        children=psutil.Process(state['pid']).children(recursive=True) if psutil.pid_exists(state['pid']) else []
        stages=[]
        for child in children:
            try:
                cmd=child.cmdline()
                if any(Path(x).name=='siglip2.py' for x in cmd):
                    stages.append('cache verification' if 'cache-text' in cmd else 'stage approval checks or fine-tuning')
            except psutil.Error: continue
        if not latest:
            phase=stages[0] if stages else 'mandatory selection preflight'
            if current and (runs/current/'training-approval.json').is_file() and len(children)>4:
                phase='fine-tuning · first epoch in progress'
        detail=f"Process {state['pid']} · attempt {state['attempt']} · {((time.time()-state['started'])/3600):.2f} hours elapsed"
    lines=[f'**{event.capitalize()} · {now} · {len(completed)}/5 complete**',
           f'{exp or "SigLIP 2"} · {phase} · repeat 1 · cuda:0']
    if detail and detail not in ids: lines.append(detail)
    if latest:
        if any(not math.isfinite(latest[k]) for k in ('train_loss','validation_loss','validation_balanced_accuracy')):
            raise ValueError('Non-finite metrics')
        best=max(rows.values(),key=lambda x:(x['validation_balanced_accuracy'],-x['validation_loss'],-x['epoch']))
        anchor=None
        wait=0
        for row in sorted(rows.values(),key=lambda x:x['epoch']):
            val=row['validation_balanced_accuracy']
            if anchor is None or val-anchor>=.001:
                anchor=val
                wait=0
            elif row['epoch']>2: wait+=1
        elapsed=sum(r['epoch_seconds'] for r in rows.values())
        speed=412576*len(rows)/elapsed
        lines.extend([f"Epoch {latest['epoch']} · {latest['global_step']:,} optimizer updates · train loss {latest['train_loss']:.7f} · validation loss {latest['validation_loss']:.7f}",
                      f"Train top-1 {latest['train_top1']:.2%} · validation top-1 {latest['validation_top1']:.2%} · balanced accuracy {latest['validation_balanced_accuracy']:.2%} · OSCR {latest['validation_oscr']:.4f} · PR-AUC {latest['validation_pr_auc']:.4f}",
                      f"Best epoch {best['epoch']} ({best['validation_balanced_accuracy']:.2%}) · patience {wait}/15 · {speed:.1f} images/s including validation · {elapsed/3600:.2f} training hours"])
        if event!='completed':
            lines.append('Completion time unavailable. Early stopping depends on future validation results.')
        ptr=runs/exp/'best'/'latest.json'
        if ptr.exists(): lines.append('Best checkpoint SHA-256 '+read(ptr)['sha256'])
    else: lines.append('Epoch metrics and throughput pending.')
    if sample:
        lines.append(f"GPU {sample['util_pct']}% · {sample['gpu_temp_c']} °C · VRAM {sample['vram_mib']}/{sample['vram_total_mib']} MiB · RAM {sample['ram_used_gib']} GiB used · C: {sample['disk_used_gib']} GiB used, {sample['disk_free_gib']} GiB free")
    return '\n\n'.join(lines)

def publish():
    with (base/'publication.lock').open('a+b') as lock:
        lock.seek(0)
        try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: return
        for path in sorted(reports.glob('*.md')):
            done=path.with_suffix('.published')
            if done.exists(): continue
            body=path.read_text(encoding='utf-8')
            marker=f'<!-- phase1-{path.stem} -->'
            try:
                page=1
                while True:
                    comments=github(api+f'/comments?per_page=100&page={page}')
                    match=next((c for c in comments if marker in c['body']),None)
                    if match or len(comments)<100: break
                    page+=1
                result=match or github(api+'/comments',body+'\n\n'+marker)
                save(done,{'url':result['html_url']})
            except Exception as exc:
                with (base/'publication-errors.log').open('a',encoding='utf-8') as log:
                    print(dt.datetime.now().isoformat(),type(exc).__name__,getattr(exc,'code',''),file=log)
                break

def report(event,detail='',sample=None):
    if sample is None:
        try: sample=snapshot()
        except Exception: sample=None
    body=status(event,detail,sample)
    name=f'{time.time_ns()}-{event}'
    path=reports/(name+'.md')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(body,encoding='utf-8')
    os.replace(tmp,path)
    publish()

# Repository reporting uses the same monitor as the existing supervisor.
# The temporary Git index keeps the approval-bound checkout clean.
ROOT = Path.cwd()
WORKSPACE = base.parent
RUN_ROOT = WORKSPACE / 'runs'
PACKAGE = WORKSPACE / 'study/approval_package'
REPORT_JSON = 'docs/training-progress.json'
REPORT_MD = 'docs/training-progress.md'
REPORTS = (REPORT_JSON, REPORT_MD)
PENDING = base / 'pending-push.json'
LAST = base / 'last-repository-update.json'
LOG = base / 'repository-monitor.log'
UNAVAILABLE = 'unavailable'
METRICS = ('train_loss', 'train_top1', 'validation_loss', 'validation_balanced_accuracy',
           'validation_top1', 'validation_top5', 'validation_macro_precision',
           'validation_macro_recall', 'validation_macro_f1', 'validation_auroc',
           'validation_oscr', 'validation_pr_auc', 'validation_tnr_at_95_tpr')
TASK = 'OSR-Phase1-SigLIP2-Hourly'


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def log(message):
    with LOG.open('a', encoding='utf-8') as stream:
        print(now(), message, file=stream)


def git(*args, data=None, index=None):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    if index:
        env['GIT_INDEX_FILE'] = str(index)
    proc = subprocess.run(['git', *args], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=90, env=env, cwd=ROOT)
    if proc.returncode:
        reason = (proc.stderr or proc.stdout).decode('utf-8', 'replace')
        raise RuntimeError('git ' + args[0] + ' failed: ' + reason[:500])
    return proc.stdout


def git_text(*args, **kwargs):
    return git(*args, **kwargs).decode('utf-8').strip()


def checkout():
    if ROOT.drive.upper() != 'C:' or ROOT.name != 'osr-research':
        raise ValueError('Expected C: osr-research')
    if git_text('branch', '--show-current') != 'main':
        raise ValueError('Expected main')
    if git_text('remote', 'get-url', 'origin') != 'https://github.com/aashutoshraj521/osr-research.git':
        raise ValueError('Unexpected origin')
    if git_text('status', '--porcelain', '--untracked-files=normal'):
        raise ValueError('Checkout has pending changes')
    return git_text('rev-parse', 'HEAD')


def fetch():
    git('fetch', 'origin')
    return git_text('rev-parse', 'refs/remotes/origin/main')


def push_pending():
    if not PENDING.exists():
        return
    pending = read(PENDING)
    commit = pending['commit']
    if git_text('rev-parse', commit + '^') != pending['parent']:
        raise ValueError('Unexpected pending parent')
    if set(git_text('diff', '--name-only', pending['parent'], commit).splitlines()) != set(pending['paths']):
        raise ValueError('Pending publication paths changed')
    if not set(pending['paths']) <= set(REPORTS) | set(SETUP):
        raise ValueError('Unapproved publication path')
    for name, digest in pending['hashes'].items():
        if hashlib.sha256(git('show', commit + ':' + name)).hexdigest() != digest:
            raise ValueError('Pending commit hash mismatch for ' + name)
    remote = fetch()
    if remote == pending['parent']:
        git('push', 'origin', commit + ':refs/heads/main')
        remote = fetch()
    if remote != commit:
        raise RuntimeError('Remote main changed. Pending commit preserved for review.')
    if git_text('ls-remote', 'origin', 'refs/heads/main').split()[0] != commit:
        raise RuntimeError('Remote main verification mismatch')
    for name, digest in pending['hashes'].items():
        if hashlib.sha256(git('show', 'origin/main:' + name)).hexdigest() != digest:
            raise ValueError('Fetched content mismatch for ' + name)
    if REPORT_JSON in pending['hashes']:
        received = json.loads(git('show', 'origin/main:' + REPORT_JSON))
        if received['updated_at'] != pending['updated_at']:
            raise ValueError('Fetched timestamp mismatch')
        save(LAST, {'commit': commit, 'updated_at': received['updated_at'], 'verified_at': now()})
    PENDING.unlink()
    log('Verified origin/main ' + commit)


def commit_files(parent, files, title, timestamp=None):
    import tempfile
    if not set(files) <= set(REPORTS) | set(SETUP):
        raise ValueError('Unexpected tracked path')
    with tempfile.TemporaryDirectory(dir=base) as temp:
        index = Path(temp) / 'index'
        git('read-tree', parent, index=index)
        for name, content in files.items():
            if len(content) > 1024 * 1024:
                raise ValueError('Oversized publication')
            if name in REPORTS and (b'C:/' in content or b'C:\\' in content or b'Users\\' in content):
                raise ValueError('Local path in report')
            blob = git_text('hash-object', '-w', '--stdin', data=content)
            git('update-index', '--add', '--cacheinfo', '100644', blob, name, index=index)
        changed = git_text('diff', '--cached', '--name-only', parent, index=index).splitlines()
        if not changed:
            return
        if not set(changed) <= set(files):
            raise ValueError('Extra files in publication')
        git('diff', '--cached', '--check', parent, index=index)
        tree = git_text('write-tree', index=index)
        commit = git_text('commit-tree', tree, '-p', parent, '-m', title)
    save(PENDING, {'parent': parent, 'commit': commit, 'paths': changed, 'updated_at': timestamp,
                   'hashes': {n: hashlib.sha256(v).hexdigest() for n, v in files.items()}})
    log('Prepared ' + commit)
    push_pending()


def process_info(state, known):
    live = {}
    for p in psutil.process_iter(['name', 'cmdline', 'create_time', 'exe']):
        if (p.info['name'] or '').lower() not in ('python.exe', 'pythonw.exe'):
            continue
        cmd = p.info['cmdline'] or []
        names = {Path(a).name for a in cmd}
        if 'train_queue.py' in names or 'run_study.py' in names or 'supervisor.py' in names or 'training_events.py' in names:
            live[p.pid] = {'role': next(n for n in ('train_queue.py','run_study.py','supervisor.py','training_events.py') if n in names),
                           'started': p.info['create_time']}
        if 'siglip2.py' in names or any(n in names for n in ('resnet50.py','vit_supcon.py','hiera_mae.py','dinov3.py','convnextv2.py')):
            exp = next((a for a in cmd if a in known), None)
            if exp and p.info['exe'] and Path(p.info['exe']).resolve() != (ROOT/'.venv/Scripts/python.exe').resolve():
                live[p.pid] = {'role':'trainer','experiment':exp, 'started':p.info['create_time'],
                               'resumed':'--resume' in cmd, 'stage':next((v for v in cmd if v in known[exp]['stages']),None)}
    active = {v['experiment']: dict(v, pid=k) for k,v in live.items() if v['role']=='trainer'}
    root = live.get(state.get('pid'))
    running = bool(root and root['role']=='run_study.py' and abs(root['started']-state.get('started',0))<10)
    return active, running, live


def checkpoint(path, expected, issues):
    if not path.is_file():
        if expected: issues.append('Missing checkpoint referenced by a pointer')
        return {'status':'missing' if expected else 'not_created','sha256':expected or UNAVAILABLE}
    if not expected:
        return {'status':'present','sha256':UNAVAILABLE}
    stat = path.stat()
    cache = base / 'monitor-checkpoints.json'
    records = read(cache) if cache.exists() else {}
    key = str(path)
    attestation = [stat.st_size, stat.st_mtime_ns, stat.st_ino, expected]
    if records.get(key) != attestation:
        actual = sha(path)
        after = path.stat()
        if (after.st_ino,after.st_mtime_ns,after.st_size) != (stat.st_ino,stat.st_mtime_ns,stat.st_size):
            return {'status':'changing','sha256':UNAVAILABLE}
        if actual != expected:
            issues.append('Checkpoint SHA-256 mismatch')
            return {'status':'mismatch','sha256':actual}
        records[key] = attestation
        save(cache, records)
    return {'status':'verified','sha256':expected}


def values(row):
    return {key: val for key, val in row.items() if key in METRICS or key.startswith(('validation_', 'train_'))
            if isinstance(val,(int,float)) and math.isfinite(val)}


def metrics(row):
    return {**dict.fromkeys(METRICS, UNAVAILABLE), **values(row)}


def stage_data(entry, folder, history, registry, issues):
    arch = entry['architecture']
    stages = [s for s in entry['stages'] if s['artifact_role'] != 'shared_frozen_text_cache']
    stage = stages[-1] if registry else stages[0]
    directory = folder
    if arch not in ('siglip2','resnet50'):
        for candidate in stages:
            subdir = folder / candidate['checkpoint_subdir']
            if subdir.is_dir():
                stage, directory = candidate, subdir
    sid = stage['stage_id']
    selection = (registry.get('stage_selection') or {}).get(sid) or {}
    pointer = directory / 'latest.json'
    latest = read(pointer) if pointer.exists() else {}
    best_file = directory / 'best/latest.json'
    best = read(best_file) if best_file.exists() else {}
    progress_file = directory / 'progress.json'
    progress = read(progress_file) if progress_file.exists() else {}
    if progress:
        selection = progress.get('selection',selection)
        history = {v['epoch']:v for v in progress.get('history',[]) if 'epoch' in v}
        latest = {'sha256':progress.get('latest_sha256'), 'path':f"epoch-{progress['epoch']:06}.pt"}
        best = {'sha256':progress.get('best_sha256')}
    latest_path = directory / latest.get('path','latest.pt')
    if not latest_path.is_relative_to(directory) or '..' in latest_path.parts:
        raise ValueError('Unexpected checkpoint path')
    if not history and latest_path.exists() and arch not in ('vit','hiera'):
        import torch
        state = torch.load(latest_path, map_location='cpu', weights_only=True, mmap=True)
        selection = state.get('selection', selection)
        history = {v['epoch']:v for v in selection.get('history',[]) if 'epoch' in v}
        if not history and 'epoch' in state:
            history = {state['epoch']:dict(state.get('metrics',{}),epoch=state['epoch'])}
        best = state.get('best_checkpoint') or best
        if not best.get('sha256'): best['sha256'] = state.get('best_sha256')
    best_hash = best.get('sha256') or registry.get('final_checkpoint_sha256')
    latest_info = checkpoint(latest_path,latest.get('sha256'),issues)
    best_info = checkpoint(directory/'best.pt',best_hash,issues)
    if registry and best_hash != registry.get('final_checkpoint_sha256'):
        issues.append('Registry and best pointer disagree')
    if registry and best_info['status'] != 'verified':
        issues.append('Final checkpoint unverified')
    rows = sorted(history.values(), key=lambda v:v['epoch'])
    last = rows[-1] if rows else {}
    policy = read(ROOT/'configs/checkpoint_policy.json')['stages'][arch+':'+sid]
    patience = policy['patience']
    key = policy['primary_metric']
    current_best = selection.get('best_epoch')
    wait = selection.get('patience_counter')
    if arch == 'siglip2' and rows:
        anchor = None
        wait = 0
        for v in rows:
            if not all(math.isfinite(v[k]) for k in ('train_loss','validation_loss',key)):
                issues.append('Non-finite training or validation metric')
                break
            value = v[key]
            if anchor is None or value-anchor >= policy['min_delta']:
                anchor,wait = value,0
            elif v['epoch'] > 2:
                wait += 1
        current_best = max(rows,key=lambda v:(v[key],-v['validation_loss'],-v['epoch']))['epoch']
        if last.get('checkpoint_sha256') != latest.get('sha256'):
            issues.append('Latest log and checkpoint pointer differ')
        if registry and current_best != selection.get('best_epoch'):
            issues.append('Best epoch and registry disagree')
    selected = history.get(current_best,{})
    if not selected and selection:
        selected = {key:selection.get('best_metric'),'validation_loss':selection.get('best_loss')}
    elapsed = sum(v['epoch_seconds'] for v in rows) if rows and all('epoch_seconds' in v for v in rows) else UNAVAILABLE
    if not rows and not latest and not registry:
        epochs = 0 if not folder.exists() else UNAVAILABLE
    else:
        epochs = selection.get('total_completed_epochs',last.get('epoch',UNAVAILABLE))
    return {'stage':sid,'completed_epochs':epochs,'current_epoch_progress':UNAVAILABLE,'elapsed_stage_seconds':UNAVAILABLE,
            'latest_optimizer_step':latest.get('optimizer_steps',last.get('global_step',UNAVAILABLE)),
            'latest_epoch':last.get('epoch',UNAVAILABLE),'best_epoch':current_best or UNAVAILABLE,
            'latest_metrics':metrics(last),'best_metrics':metrics(selected),
            'early_stopping':{'metric':key,'patience':patience,'remaining':patience-wait if wait is not None else UNAVAILABLE,
                              'status':selection.get('stopping_reason') or ('tracking' if rows else UNAVAILABLE)},
            'best_checkpoint':best_info,'latest_checkpoint':latest_info,
            'elapsed_epoch_seconds':elapsed,'estimated_completion':UNAVAILABLE,
            'epoch_history':[{**values(v),'epoch':v['epoch'],'seconds':v.get('epoch_seconds',UNAVAILABLE)} for v in rows]}
SETUP = ('scripts/monitor_training.py','docs/AGENT_WORKFLOW.md','docs/PRODUCTION_APPROVAL.md',
         'docs/PROJECT_STATUS.md','docs/CHANGELOG.md','docs/BUG_TRACKER.md')


def evaluation_metrics(entry):
    exp = entry['experiment_id']
    architecture = entry['architecture']
    path = base/'evaluation'/'repeat-1'/architecture/exp/'experiment-report.json'
    if not path.exists():
        return UNAVAILABLE
    result = read(path)
    if result['experiment_id'] != exp:
        raise ValueError('Mismatched evaluation')
    output = {}
    for detector in result.get('osr_detectors',[]):
        for view, cell in detector['evaluations'].items():
            values = cell.get('metrics')
            if values:
                output.setdefault(view,{})[detector['method']] = {
                    k: v for k,v in values.items() if isinstance(v,(int,float)) and math.isfinite(v)}
    return output or UNAVAILABLE


def collect():
    timestamp = now()
    manifest = PACKAGE/'CONSOLIDATED_APPROVAL_MANIFEST.json'
    confirmation = read(base/'manifest-confirmation.json')
    if sha(manifest) != confirmation['researcher_confirmed_sha256']:
        raise ValueError('Approval manifest mismatch')
    binding = read(manifest)
    queue = PACKAGE/'sequential_30run_queue.json'
    if sha(queue) != binding['core_artifact_sha256']['sequential_30run_queue_json']:
        raise ValueError('Queue digest mismatch')
    catalog = read(ROOT/'configs/experiment_registry.json')['experiments']
    order = read(queue)['ordered_experiment_ids']
    if len(order) != 30 or len(set(order)) != 30 or set(catalog) != set(order):
        raise ValueError('Queue and canonical registry differ')
    state = read(base/'state.json')
    queue_path = RUN_ROOT/'queue_state.json'
    full = read(queue_path) if queue_path.exists() else {}
    if full and full['ordered_experiment_ids'] != order:
        raise ValueError('Queue order mismatch')
    queue_rows = full.get('runs',{})
    scope = set(confirmation['scope'])
    if scope != set(ids) or confirmation['repeat'] != 1:
        raise ValueError('Unexpected Phase 1 scope')
    budget_path = PACKAGE/'q8_production_budget_approval.json'
    if sha(budget_path) != binding['core_artifact_sha256']['q8_production_budget_approval_json']:
        raise ValueError('Budget digest mismatch')
    budget = read(budget_path)
    global_enabled = budget['launch_authorized'] is True
    active, running, processes = process_info(state,{k:{'stages':[x['stage_id'] for x in v['stages']]} for k,v in catalog.items()})
    issues = []
    health = 'idle'
    if state.get('phase') == 'training':
        health = 'running' if running else 'terminated'
        if not running:
            issues.append('Training orchestration PID absent or changed')
        if state.get('supervisor') not in processes:
            issues.append('Supervisor absent')
        if not any(p['role']=='training_events.py' for p in processes.values()):
            issues.append('Training event observer absent')
    if full and any(p['role']=='train_queue.py' for p in processes.values()):
        health = 'running'
    if len(active)>1:
        issues.append('Multiple active experiments')
    previous = read(LAST) if LAST.exists() else {}
    if previous and time.time()-dt.datetime.fromisoformat(previous['updated_at']).timestamp()>5400:
        issues.append('Previous repository update is over 90 minutes old')
    if PENDING.exists():
        issues.append('Unpublished Git commit awaiting retry')
    sample = None
    try:
        sample = snapshot()
    except (OSError,ValueError,subprocess.SubprocessError):
        issues.append('GPU telemetry unavailable')
    resource_path = base/'resources.jsonl'
    heartbeat = UNAVAILABLE
    if resource_path.exists():
        with resource_path.open('rb') as stream:
            stream.seek(max(0,resource_path.stat().st_size-4096))
            lines = stream.read().splitlines()
        for line in reversed(lines):
            try:
                heartbeat = round(time.time() - json.loads(line)['time'],1)
                break
            except (ValueError,KeyError):
                continue
        if state.get('phase')=='training' and heartbeat != UNAVAILABLE and heartbeat>120:
            issues.append('Supervisor resource heartbeat is stale')
    if state.get('phase')=='blocked':
        issues.append('Supervisor blocked. See the local supervisor log.')
    warnings = sum(path.read_bytes().count(b'Corrupt EXIF data') for path in base.glob('train-*.err'))
    if warnings:
        issues.append(f'{warnings} EXIF warnings recorded in training logs')
    recoveries = [read(p) for p in sorted((base/'training-verification').glob('recovery-*.json'))]
    history = histories()
    records = []
    for i, exp in enumerate(order, 1):
        entry = catalog[exp]
        folder = Path(entry['checkpoint_dir_template'].format(run_root=str(RUN_ROOT)))
        if not folder.is_relative_to(RUN_ROOT):
            raise ValueError('Unexpected experiment directory')
        reg_path = folder/'final-model-registry.json'
        reg = read(reg_path) if reg_path.exists() else {}
        queue_record = queue_rows.get(exp,{})
        problems = []
        if reg and (reg.get('experiment_id')!=exp or reg.get('architecture')!=entry['architecture']
                    or reg.get('repeat')!=1 or not reg.get('completed_verified')):
            problems.append('Invalid final registry')
        row = stage_data(entry,folder,history.get(exp,{}),reg,problems)
        worker = active.get(exp)
        status = 'queued' if exp in scope or global_enabled else 'on_hold'
        if reg:
            status = 'completed'
        elif worker:
            status = 'running'
            if worker['stage']:
                row['stage'] = worker['stage']
            row['trainer_pid'] = worker['pid']
            row['resumed'] = worker['resumed']
            row['elapsed_stage_seconds'] = round(time.time()-worker['started'],1)
        elif queue_record.get('status') in ('PAUSED','FAILED','RUNNING'):
            status = queue_record['status'].lower()
            if status=='running' and health!='running':
                status = 'interrupted'
        elif exp in scope and all(r['status']=='completed' for r in records):
            if (base/'STOP').exists() or state.get('phase')=='stopped':
                status = 'paused'
            elif state.get('phase')=='blocked':
                status = 'failed'
            elif state.get('phase')=='training':
                status = 'running' if running else 'interrupted'
                row['stage'] = 'preflight or stage transition'
        elif folder.exists() and row['latest_checkpoint']['status'] not in ('missing','not_created'):
            status = 'paused'
        if status == 'running' and row['latest_epoch'] != UNAVAILABLE and row['early_stopping']['remaining'] != UNAVAILABLE:
            row['current_epoch'] = row['latest_epoch'] + 1 if row['early_stopping']['remaining'] else UNAVAILABLE
        else:
            row['current_epoch'] = UNAVAILABLE
        if queue_record.get('last_error'):
            problems.append('Queue recorded an error. See local queue state.')
        if reg:
            row['registry_sha256'] = sha(reg_path)
            row['elapsed_stage_seconds'] = sum(s.get('elapsed_seconds',0) for s in reg.get('stage_logs',[]) if s.get('stage_id')==row['stage']) or UNAVAILABLE
            record = base/'training-verification'/(exp+'.json')
            if record.exists() and read(record)['registry_sha256'] != row['registry_sha256']:
                problems.append('Registry changed since completion verification')
        if problems:
            issues.extend(f'{exp} · {problem}' for problem in problems)
            if status=='completed':
                status = 'failed'
        row.update({'architecture':entry['architecture'],'experiment_id':exp,'condition':entry['condition'],
                    'queue_position':i,'status':status,'issues':problems,'evaluation':evaluation_metrics(entry),
                    'recoveries':[{'time':r['time'],'epoch':r['epoch']} for r in recoveries if r['experiment']==exp]})
        records.append(row)
    counts = {}
    for row in records:
        counts.setdefault(row['architecture'],{})
        group = counts[row['architecture']]
        group[row['status']] = group.get(row['status'],0)+1
    commit = checkout()
    if state.get('phase') == 'training' and commit != binding['repository_commit']:
        issues.append('Active training checkout differs from approved commit')
    return {'schema':1,'updated_at':timestamp,'training_commit':commit,'repeat':1,'master_seed':42,
            'phase':state.get('phase',UNAVAILABLE),'global_launch_authorized':global_enabled,
            'architecture_progress':counts,'experiments':records,'issues':issues,
            'monitor':{'task':TASK,'interval_minutes':60,'status':'ok','previous_success':previous.get('updated_at',UNAVAILABLE),
                       'previous_commit':previous.get('commit',UNAVAILABLE),
                       'pending_issue_publications':sum(not p.with_suffix('.published').exists() for p in reports.glob('*.md'))},
            'process':{'status':health,'queue_pid':state.get('pid',UNAVAILABLE),'supervisor_pid':state.get('supervisor',UNAVAILABLE),
                       'attempt':state.get('attempt',UNAVAILABLE),'heartbeat_age_seconds':heartbeat,
                       'observer_active':any(v['role']=='training_events.py' for v in processes.values())},
            'resources':sample or UNAVAILABLE}


def markdown(data):
    process = data['process']
    resources = data['resources']
    lines = ['# Training progress', '', f"Updated {data['updated_at']} · seed 42 · repeat 1",
             '',f"**{data['phase']}** · process {process['status']} · queue PID {process['queue_pid']} · supervisor PID {process['supervisor_pid']}",
             '',f"Hourly task `{TASK}` · heartbeat age {process['heartbeat_age_seconds']} s · pending issue posts {data['monitor']['pending_issue_publications']}"]
    if resources != UNAVAILABLE:
        lines += ['',f"GPU {resources['util_pct']}% · {resources['gpu_temp_c']} °C · VRAM {resources['vram_mib']}/{resources['vram_total_mib']} MiB · RAM {resources['ram_used_gib']} GiB used · disk {resources['disk_free_gib']} GiB free"]
    lines += ['', '## Architecture progress', '', '| Architecture | Status counts |', '|---|---|']
    for name, counts in data['architecture_progress'].items():
        lines.append('| '+name+' | '+', '.join(f'{v} {k.replace("_"," ")}' for k,v in counts.items())+' |')
    lines += ['', '## Experiment queue', '', '| Position | Experiment | Stage | Status | Epochs | Best | Latest | Patience left |',
              '|---:|---|---|---|---:|---:|---:|---:|']
    for row in data['experiments']:
        lines.append(f"| {row['queue_position']} | {row['experiment_id']} | {row['stage']} | {row['status'].replace('_',' ')} | {row['completed_epochs']} | {row['best_epoch']} | {row['latest_epoch']} | {row['early_stopping']['remaining']} |")
    for row in data['experiments']:
        if row['status'] in ('queued','on_hold') and not row['epoch_history']: continue
        lines += ['', '### '+row['experiment_id'], '',
                  f"Training and validation seconds {row['elapsed_epoch_seconds']} · stage seconds {row.get('elapsed_stage_seconds',UNAVAILABLE)} · current epoch {row['current_epoch']} · within-epoch progress {row['current_epoch_progress']} · completion estimate {row['estimated_completion']}",
                  '',f"Early stopping {row['early_stopping']['status']} · optimizer steps {row['latest_optimizer_step']}"]
        for kind in ('best','latest'):
            ckpt = row[kind+'_checkpoint']
            lines += ['', f"{kind.title()} checkpoint {ckpt['status']} · `{ckpt['sha256']}`"]
        lines += ['', '| Metric | Best | Latest |', '|---|---:|---:|']
        for metric in METRICS:
            cells = [row[k+'_metrics'][metric] for k in ('best','latest')]
            lines.append('| '+metric+' | '+' | '.join(f'{v:.7g}' if isinstance(v,(int,float)) else str(v) for v in cells)+' |')
        if row['evaluation'] != UNAVAILABLE:
            lines += ['', '| View | Detector | AUROC | OSCR | PR-AUC | TNR@95 |','|---|---|---:|---:|---:|---:|']
            for view,detectors in row['evaluation'].items():
                for method,values in detectors.items():
                    cells = [values.get(k,UNAVAILABLE) for k in ('auroc','auoscr','pr_auc','tnr_at_95_tpr')]
                    lines.append('| '+view+' | '+method+' | '+' | '.join(str(v) for v in cells)+' |')
        else:
            lines += ['', 'Post-training evaluation unavailable.']
    lines += ['', '## Issues and recovery', '']
    lines.extend(['- '+issue for issue in data['issues']] or ['No current issues recorded.'])
    lines += ['', 'Full epoch histories and recorded recovery events are in the [JSON report](training-progress.json).']
    return '\n'.join(lines)+'\n'


def run_hourly():
    with (base/'repository-monitor.lock').open('a+b') as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            log('Skipped overlapping monitor')
            return
        state = read(base/'state.json')
        data = collect()
        if state['phase'] in ('training','evaluation'):
            report('hourly',state['phase'],data['resources'] if data['resources'] != UNAVAILABLE else None)
        else:
            publish()
        body = markdown(data)
        save(base/'training-progress.json',data)
        (base/'training-progress.md').write_text(body,encoding='utf-8',newline='\n')
        push_pending()
        parent = git_text('rev-parse','refs/remotes/origin/main')
        try:
            parent = fetch()
        except (RuntimeError,subprocess.SubprocessError) as exc:
            log('Fetch failed. Staging against last fetched main. ' + str(exc))
        if subprocess.run(['git','merge-base','--is-ancestor',data['training_commit'],parent]).returncode:
            raise ValueError('Remote main no longer descends from training checkout')
        files = {REPORT_JSON:(base/'training-progress.json').read_bytes(), REPORT_MD:body.encode('utf-8')}
        commit_files(parent,files,'Update training progress '+data['updated_at'],data['updated_at'])


if __name__=='__main__':
    if sys.argv[1:] == ['--preview']:
        print(markdown(collect()))
    elif sys.argv[1:] == ['--hourly']:
        try:
            run_hourly()
        except Exception as exc:
            log(type(exc).__name__+' '+str(exc))
            raise
    else:
        raise SystemExit('Expected --hourly or --preview')
