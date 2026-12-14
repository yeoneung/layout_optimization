"""Resumable eight-core execution; one instance/method group stays on one core."""
from common import *
import argparse
import collections
import importlib.metadata
import platform
import subprocess
import traceback
from portfolio_ablation import run

def freeze():
    protocol_path=ROOT/'protocol.json'
    if protocol_path.exists():
        p=read(protocol_path)
        if p['execution_sha256']!=execution_hashes():raise RuntimeError('Frozen execution code changed; use a new study')
        return p
    jobs=read(ROOT/'jobs_unfrozen.json')
    priorities={'external':0,'initialization':1,'D_quantum':2,'ablation':3,'order_diagnostic':4}
    groups=collections.OrderedDict()
    for j in jobs:groups.setdefault((j['phase'],j['fixture']),[]).append(j)
    ordered=sorted(groups.items(),key=lambda p:(priorities[p[0][0]],p[0][1]))
    workers=[[] for _ in CPUS]
    for index,(identity,batch) in enumerate(ordered):
        np.random.default_rng(seed('group_execution',*identity)).shuffle(batch)
        workers[index%len(CPUS)].extend(batch)
    import psutil
    protocol={'created_at_utc':now(),'plan_sha256':sha(ROOT/'STUDY_PLAN.md'),'execution_sha256':execution_hashes(),
      'input_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'fixtures').rglob('*')) if p.is_file()},
      'budgets_s':BUDGETS,'cpu_ids':CPUS,'workers':workers,'jobs':len(jobs),'job_counts':dict(collections.Counter(j['phase'] for j in jobs)),
      'environment':{'python':sys.version,'platform':platform.platform(),'packages':{n:importlib.metadata.version(n) for n in ['numpy','psutil','torch','ortools']},'physical_cores':psutil.cpu_count(logical=False),'logical_cores':psutil.cpu_count(logical=True)},
      'criteria':'See byte-hashed STUDY_PLAN.md; known original results disclosed; primary 60 s pointwise paired bootstrap, seed 20261209, 10000 replicates.'}
    protocol['protocol_sha256']=digest(protocol)
    atomic(protocol_path,protocol)
    atomic(ROOT/'freeze_record.json',{'frozen_at_utc':now(),'protocol_sha256':protocol['protocol_sha256'],'jobs':len(jobs),'job_counts':protocol['job_counts'],'estimated_search_wall_hours':len(jobs)*60/8/3600})
    return protocol

def worker(index):
    import psutil
    p=read(ROOT/'protocol.json');psutil.Process().cpu_affinity([CPUS[index]])
    cached=None;problem=None;meta=None;finished=0
    for job in p['workers'][index]:
        destination=ROOT/'results'/job['phase']/(job['id']+'.json')
        if destination.exists():
            if read(destination)['protocol_sha256']!=p['protocol_sha256']:raise ValueError('Result belongs to another protocol')
            finished+=1;continue
        if (ROOT/'STOP').exists():
            atomic(ROOT/'progress'/('worker_'+str(index)+'.json'),{'state':'stopped','completed':finished,'pid':os.getpid(),'time':now()});return
        if execution_hashes()!=p['execution_sha256']:raise RuntimeError('Frozen code changed during execution')
        fixture=ROOT/job['fixture']
        for f in [fixture,fixture.with_suffix('.json')]:
            if sha(f)!=p['input_sha256'][f.relative_to(ROOT).as_posix()]:raise RuntimeError('Fixture changed')
        if cached!=fixture:problem,meta=load_fixture(fixture);cached=fixture
        start=meta['starts'][job['start']]
        if not start['initialized']:raise ValueError('A scheduled run has no verified start')
        calibration=meta['D_replay'].get(str(job['evaluation_seed']),meta['D_replay'].get('0',{})).get('allowances_s')
        atomic(ROOT/'progress'/('worker_'+str(index)+'.json'),{'state':'running','completed':finished,'total':len(p['workers'][index]),'pid':os.getpid(),'cpu':CPUS[index],'job':job,'started_utc':now()})
        process=psutil.Process();before=process.cpu_times();began=time.perf_counter()
        output=run(problem,start['layout'],job['method'],p['budgets_s'],job['evaluation_seed'],job['search_seed'],calibration,job['order_index'],start['J'])
        cpu=process.cpu_times();output.update(job);output.update({'protocol_sha256':p['protocol_sha256'],'completed_utc':now(),'initial_J':start['J'],
          'default_J':meta['starts']['default'].get('J'),'source_J':meta['starts'].get('source',{}).get('J'),'beta_max':float(problem.inst.weights.no_overlap_bonus),
          'initial_cost':meta.get('initial_cost'),'worker':index,'cpu_id':CPUS[index],'process_cpu_s':cpu.user+cpu.system-before.user-before.system,
          'execution_and_audit_s':time.perf_counter()-began})
        atomic(destination,output);finished+=1
        print(index,job['phase'],job['suite'],job['geometry'],job['n'],job['fill'],job['method'],job['evaluation_seed'],job['start'],'J',round(output['rows'][-1]['J'],4),flush=True)
    atomic(ROOT/'progress'/('worker_'+str(index)+'.json'),{'state':'complete','completed':finished,'total':len(p['workers'][index]),'pid':os.getpid(),'time':now()})

def status():
    p=read(ROOT/'protocol.json');counts=collections.Counter();audited=0
    for phase in p['job_counts']:
        files=list((ROOT/'results'/phase).glob('*.json'));counts[phase]=len(files);audited+=len(files)
    return {'updated_utc':now(),'completed':audited,'total':p['jobs'],'phase_counts':dict(counts),'expected_phase_counts':p['job_counts']}

def supervise():
    import psutil
    process=psutil.Process();process.cpu_affinity(list(range(16,32)))
    lock=ROOT/'runner.lock'
    if lock.exists():
        previous=read(lock)
        try:
            owner=psutil.Process(previous['pid'])
            if abs(owner.create_time()-previous['created'])<.05:raise RuntimeError('A study supervisor is already running')
        except psutil.NoSuchProcess:pass
    atomic(lock,{'pid':os.getpid(),'created':process.create_time(),'started_utc':now()})
    p=freeze();logs=[];children=[]
    try:
        for i in range(len(CPUS)):
            log=(ROOT/'logs'/('worker_'+str(i)+'.log'));log.parent.mkdir(exist_ok=True);handle=log.open('a',encoding='utf-8');logs.append(handle)
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',str(i)],stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));children.append(child)
        while any(c.poll() is None for c in children):
            value=status();value['state']='running';value['supervisor_pid']=os.getpid();value['worker_pids']=[c.pid for c in children];atomic(ROOT/'status.json',value)
            failed=[c.returncode for c in children if c.returncode not in (None,0)]
            if failed:raise RuntimeError('Worker failed: '+str(failed)+'; see logs')
            time.sleep(10)
        value=status()
        if any(c.returncode for c in children):raise RuntimeError('Worker exited unsuccessfully')
        if value['completed']!=value['total']:
            value['state']='stopped' if (ROOT/'STOP').exists() else 'incomplete'
        else:
            value['state']='complete';atomic(ROOT/'complete.json',{'completed_at_utc':now(),'runs':value['completed'],'protocol_sha256':p['protocol_sha256']})
        atomic(ROOT/'status.json',value)
        if value['state']=='complete':
            analysis=ROOT/'code/analyze_study.py'
            if analysis.exists():subprocess.run([sys.executable,str(analysis),'--require-complete'],check=True)
    except BaseException as error:
        atomic(ROOT/'status.json',dict(status(),state='failed',error=repr(error),traceback=traceback.format_exc()))
        raise
    finally:
        for c in children:
            if c.poll() is None:c.terminate();c.wait()
        for handle in logs:handle.close()
        lock.unlink(missing_ok=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int);parser.add_argument('--freeze-only',action='store_true');args=parser.parse_args()
    if args.worker is not None:worker(args.worker)
    elif args.freeze_only:
        p=freeze();print(json.dumps(read(ROOT/'freeze_record.json'),indent=2))
    else:supervise()

if __name__=='__main__':main()
