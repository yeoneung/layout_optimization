"""Prepare verified portable fixtures and a fixed job manifest before search."""
from common import *
import argparse
import itertools
from extended_protocol import generate_cell,task_key
from witness_frontier import blf

def replay_allowances(raw):
    construction=[];allowances=[]
    for row in raw['stats']['schedule']:
        if row['start_s']>=60:continue
        if row['mode']=='ALNS':allowances.append(max(.05,float(np.median(construction[-3:])) if construction else .05))
        else:construction.append(row['elapsed_s'])
    return allowances or [max(.05,float(np.median(construction[-3:])) if construction else .05)]

def job(phase,fixture,metadata,method,rep,start='default',primary=True):
    identity=[metadata['suite'],metadata['geometry'],metadata['n'],metadata['fill'],metadata['instance']]
    return {'id':digest([phase,identity,method,rep,start])[:24],'phase':phase,'fixture':fixture.relative_to(ROOT).as_posix(),
      'method':method,'evaluation_seed':rep,'search_seed':seed(*identity,rep),
      'start':start,'primary':primary,'order_index':metadata['instance'],'suite':metadata['suite'],
      'geometry':metadata['geometry'],'n':metadata['n'],'fill':metadata['fill'],'instance':metadata['instance']}

def synthetic(raw_root):
    jobs=[];fixture_index=[];coverage=[]
    for suite,archive,seeds in [('development','test_nonadaptive',3),('frozen','test_frozen',2)]:
        directory=raw_root/archive/'test';protocol=read(directory/'protocol.json')['settings']
        for cell in protocol['cells']:
            generated=generate_cell(protocol,cell)
            for i in range(cell['instances']):
                name=task_key(cell,i);old=read(directory/'initializations'/(name+'.json'));inst=generated['inst'].take([i]);problem=LayoutProblem(inst)
                source=[(j,int(round(y)),int(round(x))) for j,(x,y) in enumerate(generated['witness'][i])]
                source_value=verify_score(problem,source)
                starts={'source':{'layout':source,'J':source_value,'initialized':True}}
                if old['initialized']:
                    verify_score(problem,old['initial_layout'],old['initial_J'])
                    starts['default']={'layout':old['initial_layout'],'J':old['initial_J'],'initialized':True,'seconds':old['initialization_s']}
                else:starts['default']={'initialized':False,'reason':old['reason'],'seconds':old['initialization_s']}
                replay={}
                if old['initialized']:
                    for rep in range(seeds):
                        path=directory/'runs'/(name+'_RR3_s'+str(rep)+'.json');rr=read(path)
                        replay[str(rep)]={'allowances_s':replay_allowances(rr),'trace_sha256':sha(path)}
                robust=suite=='development' and (i<2 or not old['initialized'])
                if robust:
                    candidates=[('source',source,source_value)]
                    if old['initialized']:candidates.append(('default',old['initial_layout'],old['initial_J']))
                    attempts=[];rng=np.random.default_rng(seed('poor_start',suite,cell['geometry'],cell['n'],cell['fill'],i));began=time.perf_counter()
                    for k in range(16):
                        t=time.perf_counter();ok,layout=blf(problem.generator,rng.permutation(problem.n))
                        value=verify_score(problem,layout) if ok else None
                        attempts.append({'attempt':k,'initialized':bool(ok),'J':value,'seconds':time.perf_counter()-t})
                        if ok:candidates.append(('random_'+str(k),layout,value))
                    selected=min(candidates,key=lambda c:c[2])
                    starts['poor']={'layout':selected[1],'J':float(selected[2]),'initialized':True,'selected':selected[0],'seconds':time.perf_counter()-began,'attempts':attempts,'pool_size':len(candidates)}
                metadata={'suite':suite,'geometry':cell['geometry'],'n':cell['n'],'fill':cell['fill'],'instance':i,
                  'cell_seed':generated['seed'],'starts':starts,'D_replay':replay,'beta_max':float(inst.weights.no_overlap_bonus),
                  'archive_phase':archive,'archive_protocol_sha256':sha(directory/'protocol.json'),'archive_init_sha256':sha(directory/'initializations'/(name+'.json'))}
                fixture=ROOT/'fixtures'/suite/(name+'.npz');save_fixture(fixture,inst,metadata)
                fixture_index.append(fixture.relative_to(ROOT).as_posix())
                coverage.append({'suite':suite,'geometry':cell['geometry'],'n':cell['n'],'fill':cell['fill'],'instance':i,'default':bool(old['initialized']),'source':True,'robustness_subset':robust})
                if old['initialized']:
                    primary=[]
                    for rep in range(seeds):
                        for method in ['RR_PD','RR_GD','D_REPLAY','RR3','M0']:primary.append(job('ablation',fixture,metadata,method,rep))
                    np.random.default_rng(seed('execution_order',suite,cell['geometry'],cell['n'],cell['fill'],i)).shuffle(primary)
                    jobs.extend(primary)
                    if suite=='frozen' and cell['n']>=128:jobs.append(job('order_diagnostic',fixture,metadata,'RR3_ORDER',2,primary=False))
                    if suite=='development' and cell['n']>=128 and i<2:
                        for rep in range(2):
                            for method in ['RR3_REPLAY','RR_PD_REPLAY','RR_GD_REPLAY']:jobs.append(job('D_quantum',fixture,metadata,method,rep,primary=False))
                if robust:
                    for rep in range(2):
                        for start in ['default','source','poor']:
                            if not starts[start]['initialized']:continue
                            methods=['RR3','M0','M1'];np.random.default_rng(seed('robust_order',cell['geometry'],cell['n'],cell['fill'],i,rep,start)).shuffle(methods)
                            for method in methods:jobs.append(job('initialization',fixture,metadata,method,rep,start,False))
            print(suite,cell['geometry'],cell['n'],cell['fill'],'fixtures ready',flush=True)
    atomic(ROOT/'fixtures/index.json',fixture_index);atomic(ROOT/'fixtures/coverage.json',coverage)
    return jobs

def external():
    import fp_core
    import flow_objective
    from ortools.sat.python import cp_model
    jobs=[];coverage=[]
    for name in ['ami33','ami49','n100','n200','n300']:
        names,w0,h0=fp_core.parse_blocks(ROOT/'input/benchmarks'/(name+'.blocks'))
        nets=fp_core.parse_nets(ROOT/'input/benchmarks'/(name+'.nets'),{name:i for i,name in enumerate(names)})
        # One fixed scale per benchmark, determined at the denser outline.
        scale=max(1,int(np.ceil(np.sqrt(float((w0*h0).sum())/.9)/128)))
        w=np.maximum(1,np.ceil(w0/scale).astype(int));h=np.maximum(1,np.ceil(h0/scale).astype(int));n=len(w)
        flow=np.zeros((n,n));retained=0;ignored_terminals=0
        for blocks,terms in nets:
            blocks=sorted(set(blocks));ignored_terminals+=len(terms)
            if len(blocks)<2:continue
            retained+=1;weight=1/(len(blocks)*(len(blocks)-1)/2)
            for a,b in itertools.combinations(blocks,2):flow[a,b]+=weight;flow[b,a]+=weight
        for fill in [.9,.8]:
            area=float((w*h).sum())/fill;W=max(int(w.max()),int(np.ceil(np.sqrt(area))));H=max(int(h.max()),int(np.ceil(area/W)))
            zeros=np.zeros((1,n));inst=InstanceBatch(w=w[None,:].astype(float),h=h[None,:].astype(float),adj=np.zeros((1,n,n)),gw=np.array([float(W)]),gh=np.array([float(H)]),edge_side=zeros.copy(),edge_bottom=zeros.copy(),edge_top=zeros.copy(),type_id=np.arange(n)[None,:],weights=Weights())
            flow_objective.activate();problem=flow_objective.FlowLayoutProblem(inst,flow)
            started=time.perf_counter();ok,layout,elapsed=problem.initial_best_contact();initializer='best_contact';status='feasible' if ok else 'failed'
            if not ok:
                model=cp_model.CpModel();xs=[];ys=[];ix=[];iy=[]
                for i in range(n):
                    x=model.new_int_var(0,W-int(w[i]),'x'+str(i));y=model.new_int_var(0,H-int(h[i]),'y'+str(i));xs.append(x);ys.append(y)
                    ix.append(model.new_fixed_size_interval_var(x,int(w[i]),'ix'+str(i)));iy.append(model.new_fixed_size_interval_var(y,int(h[i]),'iy'+str(i)))
                model.add_no_overlap_2d(ix,iy);solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=30;solver.parameters.num_search_workers=1;solver.parameters.random_seed=20261209;solver.parameters.stop_after_first_solution=True
                result=solver.solve(model);status=solver.status_name(result);initializer='CP-SAT after best_contact';ok=result in (cp_model.FEASIBLE,cp_model.OPTIMAL)
                layout=[(i,int(solver.value(ys[i])),int(solver.value(xs[i]))) for i in range(n)] if ok else None
            elapsed=time.perf_counter()-started
            value=verify_score(problem,layout) if ok else None
            metadata={'suite':'external','geometry':name,'n':n,'fill':fill,'instance':0,'benchmark':name,'scale':scale,'W':W,'H':H,
              'adapted_fill':float((w*h).sum()/(W*H)),'original_fill_in_scaled_outline':float((w0*h0).sum()/(W*H*scale**2)),
              'max_relative_side_expansion':float(max(np.max((w*scale-w0)/w0),np.max((h*scale-h0)/h0))),
              'nets':len(nets),'retained_multiblock_nets':retained,'ignored_terminal_pins':ignored_terminals,
              'initializer':initializer,'initialization_status':status,'initialization_s':elapsed,
              'starts':{'default':{'layout':layout,'J':value,'initialized':bool(ok),'seconds':elapsed}},'D_replay':{},'objective':'flow',
              'initial_cost':float(problem.cost_of(layout)) if ok else None,
              'input_sha256':{suffix:sha(ROOT/'input/benchmarks'/(name+'.'+suffix)) for suffix in ['blocks','nets','pl']}}
            fixture=ROOT/'fixtures/external'/(name+'_f'+str(round(fill*100))+'.npz');save_fixture(fixture,inst,metadata,flow)
            coverage.append({k:metadata[k] for k in ['benchmark','n','fill','initializer','initialization_status','initialization_s','adapted_fill','original_fill_in_scaled_outline']})
            if ok:
                batch=[job('external',fixture,metadata,m,rep) for rep in range(3) for m in ['RR3','M0','M1','ALNS']]
                np.random.default_rng(seed('external_order',name,fill)).shuffle(batch);jobs.extend(batch)
            print('external',name,fill,'initialized',ok,'grid',W,H,'time',round(elapsed,3),flush=True)
    flow_objective.deactivate();atomic(ROOT/'fixtures/external_coverage.json',coverage)
    return jobs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--raw-root',type=Path,help='Extracted public original phase archives');parser.add_argument('--external-only',action='store_true');args=parser.parse_args()
    if not args.external_only and args.raw_root is None:parser.error('--raw-root is required for the synthetic suites')
    import psutil
    task_process=psutil.Process()
    if hasattr(task_process,'cpu_affinity'):
        allowed=task_process.cpu_affinity()
        preferred=[cpu for cpu in allowed if cpu>=16] if psutil.cpu_count()==32 else allowed
        task_process.cpu_affinity(preferred or allowed)
    if (ROOT/'protocol.json').exists():raise RuntimeError('Already frozen: do not overwrite a comparative study')
    jobs=[] if args.external_only else synthetic(args.raw_root)
    jobs+=external()
    atomic(ROOT/'jobs_unfrozen.json',jobs)
    print('Prepared',len(jobs),'jobs. Run correctness smoke checks before freeze and launch.',flush=True)

if __name__=='__main__':main()
