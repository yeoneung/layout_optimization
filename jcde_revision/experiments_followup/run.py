"""Separate immutable follow-up; original 6,870-run inputs stay untouched."""
from pathlib import Path
import argparse,collections,dataclasses,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'experiments'
sys.path.insert(0,str(OLD/'code'))
from common import read,atomic,sha,digest,seed,load_fixture,verify_score,LayoutProblem,CPUS,BUDGETS,now,execution_hashes
from portfolio_ablation import run
from repair_baseline import run_adaptive_repair
from completion_search import run_anytime

def fixtures():
    values=[]
    for p in sorted((OLD/'fixtures/development').glob('*.json')):
        m=read(p)
        if 'poor' in m['starts'] and m['starts']['default']['initialized']:values.append(p.with_suffix('.npz'))
    assert len(values)==32
    return values

def prepare(index):
    import psutil,numpy as np
    psutil.Process().cpu_affinity([CPUS[index]])
    for i,path in enumerate(fixtures()):
        if i%8!=index:continue
        target=ROOT/'starts'/(path.stem+'.json')
        if target.exists():continue
        base,meta=load_fixture(path);default=meta['starts']['default'];initial=default['J'];beta=meta['beta_max'];began=time.perf_counter()
        inst=dataclasses.replace(base.inst,weights=dataclasses.replace(base.inst.weights,adj_weight=-base.inst.weights.adj_weight),edge_side=-base.inst.edge_side,edge_bottom=-base.inst.edge_bottom,edge_top=-base.inst.edge_top)
        inverse=LayoutProblem(inst)
        candidates=[]
        for horizontal,vertical in [(False,False),(True,False),(False,True),(True,True)]:
            layout=[(j,base.gh-int(base.ih[j])-y if vertical else y,base.gw-int(base.iw[j])-x if horizontal else x) for j,y,x in default['layout']]
            value=verify_score(base,layout)
            assert abs(verify_score(inverse,layout)-(2*beta-value))<1e-7
            candidates.append((value,layout))
        value,layout=min(candidates,key=lambda v:v[0])
        inv=run_anytime(inverse,layout,'M0',[0.,30.],seed=seed('adverse-G',path.stem),initial_value=2*beta-value)
        layout=inv['rows'][-1]['layout'];value=verify_score(base,layout)
        assert abs(verify_score(inverse,layout)-(2*beta-value))<1e-7
        inv=run_adaptive_repair(inverse,layout,[0.,60.],seed('adverse-D',path.stem),'small_beam',initial_value=2*beta-value)
        layout=inv['rows'][-1]['layout'];value=verify_score(base,layout)
        assert abs(inv['rows'][-1]['J']-(2*beta-value))<1e-7
        assert value<=initial+1e-7
        atomic(target,{'fixture':path.relative_to(OLD).as_posix(),'layout':layout,'J':value,'default_J':initial,'beta_max':beta,'drop_pct':100*(initial-value)/(initial-beta),'target_pct':15,'target_met':(initial-value)/(initial-beta)>=.15,'preparation_s':time.perf_counter()-began,'inverse_identity_verified':True})
        print('PREP',path.stem,'drop',round(100*(initial-value)/(initial-beta),2),flush=True)

def freeze():
    target=ROOT/'protocol.json'
    if target.exists():return read(target)
    inputs=fixtures();assert all((ROOT/'starts'/(p.stem+'.json')).exists() for p in inputs)
    groups=[]
    for path in inputs:
        meta=read(path.with_suffix('.json'));jobs=[]
        for start in ['default','degraded']:
            for method in ['M0','M1','RR3','RR_GD']:
                for rep in range(2):
                    j={'phase':'adverse','fixture':path.relative_to(OLD).as_posix(),'start':start,'method':method,'evaluation_seed':rep,'geometry':meta['geometry'],'n':meta['n'],'fill':meta['fill'],'instance':meta['instance'],'search_seed':seed(meta['suite'],meta['geometry'],meta['n'],meta['fill'],meta['instance'],rep)}
                    j['id']=digest(j)[:24];jobs.append(j)
        import numpy as np
        np.random.default_rng(seed('followup-order',path.stem)).shuffle(jobs);groups.append(jobs)
    for path in sorted((OLD/'fixtures/external').glob('*.npz')):
        meta=read(path.with_suffix('.json'));jobs=[]
        for rep in range(3):
            j={'phase':'external_GD','fixture':path.relative_to(OLD).as_posix(),'start':'default','method':'RR_GD','evaluation_seed':rep,'geometry':meta['geometry'],'n':meta['n'],'fill':meta['fill'],'instance':meta['instance'],'search_seed':seed(meta['suite'],meta['geometry'],meta['n'],meta['fill'],meta['instance'],rep)}
            j['id']=digest(j)[:24];jobs.append(j)
        groups.append(jobs)
    workers=[[] for _ in CPUS]
    for i,g in enumerate(groups):workers[i%8].extend(g)
    p={'created_utc':now(),'plan_sha256':sha(ROOT/'PLAN.md'),'runner_sha256':sha(Path(__file__)),'original_execution_sha256':execution_hashes(),'start_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sorted((ROOT/'starts').glob('*.json'))},'workers':workers,'jobs':sum(map(len,workers)),'cpu_ids':CPUS,'original_protocol_sha256':read(OLD/'protocol.json')['protocol_sha256']}
    p['protocol_sha256']=digest(p);assert p['jobs']==542;atomic(target,p);return p

def worker(index):
    import psutil
    psutil.Process().cpu_affinity([CPUS[index]]);p=read(ROOT/'protocol.json')
    assert sha(Path(__file__))==p['runner_sha256'] and execution_hashes()==p['original_execution_sha256']
    previous=None
    for job in p['workers'][index]:
        destination=ROOT/'results'/job['phase']/(job['id']+'.json')
        if destination.exists():assert read(destination)['protocol_sha256']==p['protocol_sha256'];continue
        fixture=OLD/job['fixture']
        if fixture!=previous:problem,meta=load_fixture(fixture);previous=fixture
        start=read(ROOT/'starts'/(fixture.stem+'.json')) if job['start']=='degraded' else meta['starts']['default']
        atomic(ROOT/'progress'/f'{index}.json',{'job':job,'started_utc':now(),'pid':os.getpid()})
        output=run(problem,start['layout'],job['method'],BUDGETS,job['evaluation_seed'],job['search_seed'],instance_index=meta['instance'],initial_value=start['J'])
        output.update(job);output.update({'protocol_sha256':p['protocol_sha256'],'completed_utc':now(),'initial_J':start['J'],'default_J':meta['starts']['default']['J'],'beta_max':meta.get('beta_max',float(problem.inst.weights.no_overlap_bonus)),'initial_cost':meta.get('initial_cost'),'worker':index,'cpu_id':CPUS[index]})
        atomic(destination,output);print('RUN',index,job['phase'],fixture.stem,job['start'],job['method'],job['evaluation_seed'],flush=True)

def supervise():
    import psutil
    psutil.Process().cpu_affinity(list(range(16,32)));ROOT.joinpath('logs').mkdir(exist_ok=True)
    handles=[]
    def stage(option):
        children=[]
        for i in range(8):
            h=(ROOT/'logs'/f'{option}_{i}.log').open('a',encoding='utf-8');handles.append(h)
            children.append(subprocess.Popen([sys.executable,str(Path(__file__)),option,str(i)],stdout=h,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
        while any(c.poll() is None for c in children):
            failed=[c.returncode for c in children if c.returncode not in (None,0)]
            if failed:raise RuntimeError('Follow-up worker failed: '+str(failed))
            counts=collections.Counter(p.parent.name for p in (ROOT/'results').glob('*/*.json'))
            atomic(ROOT/'status.json',{'updated_utc':now(),'stage':option,'prepared':len(list((ROOT/'starts').glob('*.json'))),'completed':sum(counts.values()),'counts':dict(counts),'expected':542,'state':'running','supervisor_pid':os.getpid()})
            time.sleep(5)
        if any(c.returncode for c in children):raise RuntimeError('Follow-up worker failed')
    try:
        stage('--prepare');freeze();stage('--worker')
        counts=collections.Counter(p.parent.name for p in (ROOT/'results').glob('*/*.json'));assert sum(counts.values())==542
        atomic(ROOT/'complete.json',{'completed_utc':now(),'runs':542});atomic(ROOT/'status.json',{'updated_utc':now(),'completed':542,'expected':542,'state':'complete','counts':dict(counts)})
    except BaseException as error:
        atomic(ROOT/'status.json',{'state':'failed','error':repr(error),'traceback':traceback.format_exc()});raise
    finally:
        for h in handles:h.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',type=int);p.add_argument('--worker',type=int);a=p.parse_args()
    prepare(a.prepare) if a.prepare is not None else worker(a.worker) if a.worker is not None else supervise()
