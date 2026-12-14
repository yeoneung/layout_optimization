"""Incremental analysis; incomplete phases are never labelled completed evidence."""
from common import *
import argparse
import csv
from collections import defaultdict,Counter
from analyze_extended_study import paired_interval

OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
METHODS={'ablation':['RR3','RR_PD','RR_GD','D_REPLAY','M0'],'D_quantum':['RR3_REPLAY','RR_PD_REPLAY','RR_GD_REPLAY']}

def save_csv(name,rows):
    if not rows:return
    destination=OUT/name;temporary=destination.with_suffix('.tmp')
    with temporary.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temporary.replace(destination)

def cache_run(raw):
    schedule=raw['stats'].get('schedule',[]);rounds=[s for s in schedule if s['start_s']<60]
    shares={m:sum(max(0,min(60,s['start_s']+s['elapsed_s'])-s['start_s']) for s in rounds if s['mode']==m)/60 for m in ['M1','M0','ALNS']}
    allowances=[s['requested_s'] for s in rounds if s['mode']=='ALNS']
    value={k:raw.get(k) for k in ['id','phase','fixture','suite','geometry','n','fill','instance','method','evaluation_seed','start','primary','default_J','source_J','beta_max','initial_J','initial_cost','starting_order','call_wall_s','search_call_cpu_s']}
    value['rows']={str(float(r['budget_s'])):float(r['J']) for r in raw['rows']}
    value['audit']=raw['audit'];value['rounds']=len(rounds) if schedule else raw['stats'].get('reconstructions',0)
    value['D_requested_mean_s']=float(np.mean(allowances)) if allowances else None
    value['time_shares']=shares;return value

def geometry_mean(data,field):
    groups=defaultdict(list)
    for r in data:groups[r['geometry']].append(r[field])
    return float(np.mean([np.mean(v) for v in groups.values()]))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    import psutil
    task_process=psutil.Process()
    if hasattr(task_process,'cpu_affinity'):
        allowed=task_process.cpu_affinity()
        preferred=[cpu for cpu in allowed if cpu>=16] if psutil.cpu_count()==32 else allowed
        task_process.cpu_affinity(preferred or allowed)
    protocol=read(ROOT/'protocol.json');cache_path=OUT/'run_index.json';cache=read(cache_path) if cache_path.exists() else {}
    new=0
    for path in (ROOT/'results').glob('*/*.json'):
        if path.stem not in cache:
            raw=read(path)
            if raw['protocol_sha256']!=protocol['protocol_sha256']:raise ValueError('Mixed protocols')
            if not all(raw['audit'][k] for k in ['independent_feasible','objective_recomputed','non_worsening']):raise ValueError('Unaudited result')
            cache[path.stem]=cache_run(raw);new+=1
    atomic(cache_path,cache)
    counts=Counter(r['phase'] for r in cache.values())
    phase_states={phase:{'completed':counts[phase],'expected':count,'complete':counts[phase]==count} for phase,count in protocol['job_counts'].items()}
    atomic(OUT/'completion.json',{'updated_utc':now(),'new_records':new,'phases':phase_states,'total_completed':len(cache),'total_expected':protocol['jobs']})
    quality=[];contrasts=[];allocation=[];ranks=[];complete_instances={}
    for phase,methods in METHODS.items():
        table=defaultdict(lambda:defaultdict(list))
        for r in cache.values():
            if r['phase']==phase:table[(r['suite'],r['geometry'],r['n'],r['fill'],r['instance'])][r['method']].append(r)
        complete={k:v for k,v in table.items() if all(len(v[m])==(3 if k[0]=='development' and phase=='ablation' else 2) for m in methods)}
        complete_instances[phase]=len(complete)
        for suite,n,fill in sorted({(k[0],k[2],k[3]) for k in complete}):
            keys=sorted(k for k in complete if (k[0],k[2],k[3])==(suite,n,fill))
            for budget in [10.,30.,60.]:
                vals={metric:{m:[] for m in methods} for metric in ['original_pct','bonus_free_pct','absolute_J']}
                for k in keys:
                    for m in methods:
                        rs=complete[k][m]
                        for metric in vals:
                            if metric=='absolute_J':v=np.mean([r['rows'][str(budget)] for r in rs])
                            else:
                                denom=lambda r:r['initial_J'] if metric=='original_pct' else r['initial_J']-r['beta_max']
                                v=np.mean([100*(r['rows'][str(budget)]-r['initial_J'])/denom(r) for r in rs])
                            vals[metric][m].append(float(v))
                for metric,values in vals.items():
                    if metric=='original_pct':
                        ranked={m:[] for m in methods}
                        for j,k in enumerate(keys):
                            row=[values[m][j] for m in methods]
                            for m,v in zip(methods,row):ranked[m].append(1+sum(x>v for x in row)+.5*(sum(x==v for x in row)-1))
                        for m in methods:
                            bg=defaultdict(list)
                            for k,v in zip(keys,ranked[m]):bg[k[1]].append(v)
                            ranks.append(dict(phase=phase,suite=suite,n=n,fill=fill,budget_s=budget,method=m,instances=len(keys),mean_rank=float(np.mean([np.mean(v) for v in bg.values()])),phase_complete=phase_states[phase]['complete']))
                    for m in methods:
                        by_geom=defaultdict(list)
                        for k,v in zip(keys,values[m]):by_geom[k[1]].append(v)
                        quality.append(dict(phase=phase,phase_complete=phase_states[phase]['complete'],suite=suite,n=n,fill=fill,budget_s=budget,metric=metric,method=m,instances=len(keys),mean=float(np.mean([np.mean(v) for v in by_geom.values()]))))
                    full=methods[0]
                    for control in methods[1:]:
                        delta=np.array(values[full])-np.array(values[control]);point,lo,hi=paired_interval(delta,[k[1] for k in keys],20261209,10000)
                        contrasts.append(dict(phase=phase,phase_complete=phase_states[phase]['complete'],suite=suite,n=n,fill=fill,budget_s=budget,metric=metric,method=full,control=control,instances=len(keys),diff=point,ci_low=lo,ci_high=hi))
            for m in methods:
                by_geom=defaultdict(list)
                for k in keys:
                    for r in complete[k][m]:by_geom[k[1]].append(r)
                row=dict(phase=phase,phase_complete=phase_states[phase]['complete'],suite=suite,n=n,fill=fill,method=m,instances=len(keys),runs=sum(len(v) for v in by_geom.values()))
                for mode,name in [('M1','P4'),('M0','G'),('ALNS','D')]:row[name+'_time_share']=float(np.mean([np.mean([r['time_shares'][mode] for r in rs]) for rs in by_geom.values()]))
                row['mean_rounds']=float(np.mean([np.mean([r['rounds'] for r in rs]) for rs in by_geom.values()]))
                ds=[r['D_requested_mean_s'] for rs in by_geom.values() for r in rs if r['D_requested_mean_s'] is not None];row['D_requested_mean_s']=float(np.mean(ds)) if ds else None
                allocation.append(row)
    external=[]
    groups=defaultdict(list)
    for r in cache.values():
        if r['phase']=='external':groups[(r['geometry'],r['fill'],r['method'])].append(r)
    for (bench,fill,m),rs in sorted(groups.items()):
        if len(rs)!=3:continue
        for budget in [10.,30.,60.]:
            cost_reduction=[100*(r['rows'][str(budget)]-r['initial_J'])/r['initial_cost'] for r in rs]
            external.append(dict(benchmark=bench,n=rs[0]['n'],fill=fill,budget_s=budget,method=m,seeds=3,mean_reduction_pct=float(np.mean(cost_reduction)),sd_reduction_pct=float(np.std(cost_reduction,ddof=1)),mean_final_J=float(np.mean([r['rows'][str(budget)] for r in rs])),phase_complete=phase_states['external']['complete']))
    starts=[];startgroups=defaultdict(list)
    for r in cache.values():
        if r['phase']=='initialization':startgroups[(r['fixture'],r['start'],r['method'])].append(r)
    for (fixture,start,m),rs in sorted(startgroups.items()):
        if len(rs)!=2:continue
        for budget in [10.,30.,60.]:
            default=rs[0]['default_J'];beta=rs[0]['beta_max'];common=[100*(r['rows'][str(budget)]-default)/(default-beta) for r in rs] if default is not None else None
            starts.append(dict(fixture=fixture,geometry=rs[0]['geometry'],n=rs[0]['n'],fill=rs[0]['fill'],instance=rs[0]['instance'],start=start,method=m,budget_s=budget,seeds=2,initial_J=rs[0]['initial_J'],default_J=default,mean_final_J=float(np.mean([r['rows'][str(budget)] for r in rs])),common_default_bonus_free_pct=float(np.mean(common)) if common else None,phase_complete=phase_states['initialization']['complete']))
    order=[];ogroups=defaultdict(list)
    for r in cache.values():
        if r['phase'] in ['ablation','order_diagnostic'] and r['method'] in ['RR3','RR3_ORDER','RR_PD','RR_GD']:
            ogroups[(r['suite'],r['n'],r['fill'],r['method'].replace('_ORDER',''),','.join(r['starting_order']))].append(r)
    for (suite,n,fill,m,opening),rs in sorted(ogroups.items()):
        order.append(dict(suite=suite,n=n,fill=fill,method=m,starting_order=opening,runs=len(rs),mean_60s_pct=float(np.mean([100*(r['rows']['60.0']-r['initial_J'])/r['initial_J'] for r in rs])),interpretation='descriptive; starting order and evaluation seed are not independently randomized'))
    save_csv('quality.csv',quality);save_csv('contrasts.csv',contrasts);save_csv('allocation.csv',allocation);save_csv('ranks.csv',ranks);save_csv('external.csv',external);save_csv('initialization.csv',starts);save_csv('order.csv',order)
    archive_path=ROOT.parent/'analysis/archive_M0_controls.csv'
    drift=[]
    if archive_path.exists():
        archived=list(csv.DictReader(archive_path.open(encoding='utf-8')))
        old=defaultdict(list);current=defaultdict(list)
        for r in archived:old[(r['suite'],r['geometry'],int(r['n']),float(r['fill']),int(r['instance']),float(r['budget_s']))].append(float(r['original_pct']))
        for r in cache.values():
            if r['phase']!='ablation' or r['method']!='M0':continue
            for b in [10.,30.,60.]:current[(r['suite'],r['geometry'],r['n'],r['fill'],r['instance'],b)].append(100*(r['rows'][str(b)]-r['initial_J'])/r['initial_J'])
        for suite,n,fill,b in sorted({(k[0],k[2],k[3],k[5]) for k in current}):
            keys=sorted(k for k in current if (k[0],k[2],k[3],k[5])==(suite,n,fill,b) and len(current[k])==(3 if suite=='development' else 2) and k in old)
            if not keys:continue
            delta=[np.mean(current[k])-np.mean(old[k]) for k in keys];point,lo,hi=paired_interval(delta,[k[1] for k in keys],20261209,10000)
            drift.append(dict(suite=suite,n=n,fill=fill,budget_s=b,instances=len(keys),new_M0_minus_archived_M0_pp=point,ci_low=lo,ci_high=hi,phase_complete=phase_states['ablation']['complete']))
        save_csv('M0_drift.csv',drift)
    audit={'updated_utc':now(),'runs':len(cache),'all_independent_feasibility_objective_audits_passed':True,'complete_instances':complete_instances,
      'median_cpu_wall_ratio':float(np.median([r['search_call_cpu_s']/r['call_wall_s'] for r in cache.values()])) if cache else None,'phase_states':phase_states}
    atomic(OUT/'audit.json',audit)
    if (ROOT/'complete.json').exists():
        decisions=[]
        for control in ['RR_PD','RR_GD','D_REPLAY']:
            cells=[r for r in contrasts if r['phase']=='ablation' and r['suite']=='frozen' and r['budget_s']==60 and r['metric']=='original_pct' and r['control']==control]
            decisions.append({'control':control,'cells':len(cells),'positive_intervals':sum(r['ci_low']>0 for r in cells),'negative_intervals':sum(r['ci_high']<0 for r in cells),'largest_cell_mean_deficit':max([max(0,-r['diff']) for r in cells],default=None),'criterion_met':len(cells)==8 and sum(r['ci_low']>0 for r in cells)>=6 and all(r['diff']>=-1 for r in cells)})
        atomic(OUT/'decision.json',{'prespecified_criteria':decisions,'retain_general_three_arm_necessity_claim':all(r['criterion_met'] for r in decisions),'interpretation':'pointwise descriptive support; no universal necessity or formal noninferiority claim'})
    print(json.dumps(audit,indent=2))
    if args.require_complete and any(not r['complete'] for r in phase_states.values()):raise RuntimeError('Study incomplete; not a final report')
    if args.require_complete:
        refresh=ROOT.parent/'scripts/refresh_revision.py'
        if refresh.exists():
            import subprocess
            # Keep experimental completion separate from document build success.
            result=subprocess.run([sys.executable,str(refresh),'--final','--analysis-ready'])
            if result.returncode:print('All searches finished; document refresh failed. See revision_assets/refresh_status.json and supervisor logs.',flush=True)

if __name__=='__main__':main()
