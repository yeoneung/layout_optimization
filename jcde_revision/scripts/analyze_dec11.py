"""Reproduce the second audit's claims and analyse the separate follow-up."""
from pathlib import Path
import argparse,collections,csv,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/code'))
from common import read,atomic
import numpy as np
from analyze_extended_study import paired_interval
OUT=ROOT/'analysis/dec11';OUT.mkdir(exist_ok=True)

def save(name,rows):
    if not rows:return
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def effect(delta,strata,bootstrap_seed=20261209):
    p,lo,hi=paired_interval(delta,strata,bootstrap_seed,10000)
    return {'diff':p,'ci_low':lo,'ci_high':hi}
def means(rs,budget,denom='original'):
    grouped=collections.defaultdict(list)
    for r in rs:
        key=(r['suite'],r['geometry'],r['n'],r['fill'],r['instance'])
        d=r['initial_J'] if denom=='original' else r['default_J']-r['beta_max']
        grouped[key].append(100*(r['rows'][str(float(budget))]-r['initial_J'])/d)
    return {k:float(np.mean(v)) for k,v in grouped.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--report-root',type=Path,default=ROOT.parents[1]/'itor_revision/reports');args=p.parse_args()
    import psutil
    pr=psutil.Process();allowed=pr.cpu_affinity();pr.cpu_affinity([i for i in allowed if i>=16] or allowed)
    ex=ROOT/'experiments';cache=read(ex/'reports/run_index.json');protocol=read(ex/'protocol.json');assignment={j['id']:i for i,g in enumerate(protocol['workers']) for j in g}
    cpu=[]
    for i in range(8):
        rs=[r for k,r in cache.items() if assignment[k]==i];ratios=[r['search_call_cpu_s']/r['call_wall_s'] for r in rs]
        cpu.append(dict(worker=i,cpu_id=protocol['cpu_ids'][i],runs=len(rs),median_cpu_wall=float(np.median(ratios)),below_097=sum(v<.97 for v in ratios)))
    save('cpu.csv',cpu)
    core=collections.defaultdict(set)
    for k,r in cache.items():
        if r['phase']=='ablation':core[(r['suite'],r['geometry'],r['n'],r['fill'],r['instance'])].add(assignment[k])
    assert len(core)==473 and all(len(v)==1 for v in core.values())
    gd=[];sensitivity=[];changed=0
    for suite in ['development','frozen']:
        rs=[r for r in cache.values() if r['phase']=='ablation' and r['suite']==suite]
        for n in [32,64,128,256]:
            for fill in [.9,.95]:
                cell=[r for r in rs if r['n']==n and r['fill']==fill]
                for budget in [10,30,60]:
                    a=means([r for r in cell if r['method']=='RR_GD'],budget);b=means([r for r in cell if r['method']=='M0'],budget);keys=sorted(a)
                    gd.append(dict(suite=suite,n=n,fill=fill,budget_s=budget,instances=len(keys),**effect([a[k]-b[k] for k in keys],[k[1] for k in keys])))
                for control in ['RR_PD','RR_GD','D_REPLAY','M0']:
                    a=means([r for r in cell if r['method']=='RR3'],60);b=means([r for r in cell if r['method']==control],60);keys=sorted(a);kept=[k for k in keys if core[k]!={2}]
                    all_e=effect([a[k]-b[k] for k in keys],[k[1] for k in keys]);without=effect([a[k]-b[k] for k in kept],[k[1] for k in kept])
                    cls=lambda e:1 if e['ci_low']>0 else (-1 if e['ci_high']<0 else 0)
                    changed+=cls(all_e)!=cls(without)
                    sensitivity.append(dict(suite=suite,n=n,fill=fill,control=control,instances=len(keys),kept_instances=len(kept),all_diff=all_e['diff'],all_low=all_e['ci_low'],all_high=all_e['ci_high'],**without,classification_changed=cls(all_e)!=cls(without)))
    save('GD_minus_G.csv',gd);save('core_sensitivity.csv',sensitivity)
    original_report=args.report_root/'test_report_pooled16/quality.csv'
    if original_report.exists():
        archived=list(csv.DictReader(original_report.open(encoding='utf-8')));quality=list(csv.DictReader((ex/'reports/quality.csv').open(encoding='utf-8')));seven=[]
        for method,old_method in [('P4','M1'),('P4+G','INTERLEAVE')]:
            for r in archived:
                if r['method']==old_method and float(r['budget_s'])==60:seven.append(dict(method=method,n=r['n'],fill=r['fill'],mean=r['improvement_pct'],provenance='archived'))
        for method in ['RR3','RR_PD','RR_GD','D_REPLAY','M0']:
            for r in quality:
                if r['phase']=='ablation' and r['suite']=='development' and r['metric']=='original_pct' and r['method']==method and float(r['budget_s'])==60:seven.append(dict(method={'RR3':'PORT3-R','RR_PD':'P4+D','RR_GD':'G+D','D_REPLAY':'reset D','M0':'G'}[method],n=r['n'],fill=r['fill'],mean=r['mean'],provenance='direct phase'))
        assert len(seven)==56;save('seven_controls.csv',seven)
    archived_frozen=args.report_root/'test_frozen_report/quality.csv'
    if archived_frozen.exists():
        old=list(csv.DictReader(archived_frozen.open(encoding='utf-8')));current=list(csv.DictReader((ex/'reports/quality.csv').open(encoding='utf-8')));reset=[]
        for n in [32,64,128,256]:
            for f in [.9,.95]:
                a=next(r for r in current if r['phase']=='ablation' and r['suite']=='frozen' and r['method']=='D_REPLAY' and r['metric']=='original_pct' and int(r['n'])==n and float(r['fill'])==f and float(r['budget_s'])==60)
                b=next(r for r in old if r['method']=='ALNS:small_beam' and int(r['n'])==n and float(r['fill'])==f and float(r['budget_s'])==60)
                reset.append(dict(n=n,fill=f,reset_D_mean=a['mean'],archived_ALNS_mean=b['improvement_pct'],diff=float(a['mean'])-float(b['improvement_pct']),provenance='cross-phase descriptive mean difference, not isolated reset effect'))
        save('reset_D_vs_ALNS.csv',reset)
    orders=[]
    for n in [128,256]:
        for fill in [.9,.95]:
            for method in ['RR3','RR_GD','RR_PD','M0']:
                rs=[r for r in cache.values() if r['phase'] in ['ablation','order_diagnostic'] and r['method'] in ([method,'RR3_ORDER'] if method=='RR3' else [method]) and r['n']==n and r['fill']==fill]
                for order in sorted({tuple(r['starting_order']) for r in rs}):
                    selected=[r for r in rs if tuple(r['starting_order'])==order]
                    for b in [1,3,10,30,60]:
                        orders.append(dict(n=n,fill=fill,method=method,starting_order=','.join(order),runs=len(selected),budget_s=b,mean_improvement_pct=float(np.mean([100*(r['rows'][str(float(b))]-r['initial_J'])/r['initial_J'] for r in selected])),scope='run-level mean over both suites; order confounded with seed'))
    save('opening_order.csv',orders)
    rounds=collections.defaultdict(list);gain=collections.defaultdict(list)
    for path in sorted(list((ex/'results/ablation').glob('*.json'))+list((ex/'results/order_diagnostic').glob('*.json'))):
        c=cache[path.stem]
        if c['method'] not in ['RR3','RR3_ORDER','RR_GD']:continue
        raw=read(path);schedule=raw['stats']['schedule']
        if c['method'] in ['RR3','RR3_ORDER'] and c['n'] in [128,256] and schedule:
            s=schedule[0];rounds[(c['n'],c['fill'],s['mode'])].append(s['elapsed_s'])
        if c['method']=='RR_GD':
            total=sum(s['gain'] for s in schedule if s['start_s']<60)
            if total>1e-12:gain[(c['suite'],c['n'],c['fill'])].append(sum(s['gain'] for s in schedule if s['start_s']<60 and s['mode']=='M0')/total)
    save('first_round.csv',[dict(n=n,fill=f,opening=m,runs=len(v),median_s=float(np.median(v))) for (n,f,m),v in sorted(rounds.items())])
    save('GD_gain_share.csv',[dict(suite=s,n=n,fill=f,positive_gain_runs=len(v),G_gain_share=float(np.mean(v))) for (s,n,f),v in sorted(gain.items())])
    starts=list(csv.DictReader((ex/'reports/initialization.csv').open(encoding='utf-8')));start_effects=[];equal={}
    for method in ['RR3','M0','M1']:
        selected=[r for r in starts if r['method']==method and float(r['budget_s'])==60 and r['default_J']]
        values={(r['fixture'],r['start']):float(r['common_default_bonus_free_pct']) for r in selected}
        for start in ['source','poor']:
            keys=sorted({r['fixture'] for r in selected});meta={k:read((ex/k).with_suffix('.json')) for k in keys}
            delta=[values[(k,start)]-values[(k,'default')] for k in keys];strata=[meta[k]['geometry'] for k in keys]
            start_effects.append(dict(method=method,start=start,instances=len(keys),**effect(delta,strata)));equal[method+'_'+start]=sum(abs(v)<1e-9 for v in delta)
    save('original_start_effects.csv',start_effects)
    follow=ROOT/'experiments_followup';follow_state={'complete':(follow/'complete.json').exists()}
    if follow_state['complete']:
        fp=read(follow/'protocol.json');expected={j['id']:j for g in fp['workers'] for j in g};found={};follow_external=[];by=collections.defaultdict(list);follow_cpu=collections.defaultdict(list);follow_workers={}
        for path in sorted((follow/'results').glob('*/*.json')):
            r=read(path);assert r['id'] in expected and all(r[k]==v for k,v in expected[r['id']].items());assert r['protocol_sha256']==fp['protocol_sha256'] and all(r['audit'][k] for k in ['independent_feasible','objective_recomputed','non_worsening']);found[r['id']]=True
            follow_cpu[r['worker']].append(r['search_call_cpu_s']/r['call_wall_s'])
            if r['phase']=='adverse':
                follow_workers[r['fixture']]=r['worker']
                for row in r['rows']:
                    if row['budget_s'] in [10,30,60]:by[(r['fixture'],r['method'],r['start'],row['budget_s'])].append(row['J'])
            else:
                for row in r['rows']:
                    if row['budget_s'] in [10,30,60]:follow_external.append(dict(benchmark=r['geometry'],fill=r['fill'],evaluation_seed=r['evaluation_seed'],budget_s=row['budget_s'],reduction_pct=100*(row['J']-r['initial_J'])/r['initial_cost'],J=row['J'],cpu_wall=r['search_call_cpu_s']/r['call_wall_s']))
        assert set(found)==set(expected) and len(found)==542
        save('followup_cpu.csv',[dict(worker=i,cpu_id=fp['cpu_ids'][i],runs=len(v),median_cpu_wall=float(np.median(v)),below_097=sum(x<.97 for x in v)) for i,v in sorted(follow_cpu.items())])
        adverse=[];adverse_effects=[];method_effects=[]
        for fixture,method,start,b in sorted(by):
            m=read((ex/fixture).with_suffix('.json'));d=m['starts']['default']['J'];beta=m['beta_max'];v=float(np.mean(by[(fixture,method,start,b)]));assert len(by[(fixture,method,start,b)])==2
            adverse.append(dict(fixture=fixture,n=m['n'],fill=m['fill'],geometry=m['geometry'],method=method,start=start,budget_s=b,mean_final_J=v,common_default_pct=100*(v-d)/(d-beta)))
        for method in ['M0','M1','RR3','RR_GD']:
            for b in [10,30,60]:
                rows=[r for r in adverse if r['method']==method and r['budget_s']==b];vs={(r['fixture'],r['start']):r['common_default_pct'] for r in rows};keys=sorted({r['fixture'] for r in rows});meta={r['fixture']:r for r in rows}
                adverse_effects.append(dict(method=method,budget_s=b,instances=len(keys),**effect([vs[(k,'degraded')]-vs[(k,'default')] for k in keys],[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys],20261211)))
        for start in ['default','degraded']:
            for b in [10,30,60]:
                rs=[r for r in adverse if r['start']==start and r['budget_s']==b];vs={(r['fixture'],r['method']):r['common_default_pct'] for r in rs};keys=sorted({r['fixture'] for r in rs});meta={r['fixture']:r for r in rs}
                for method,control in [('RR3','RR_GD'),('RR_GD','M0')]:
                    method_effects.append(dict(start=start,budget_s=b,method=method,control=control,instances=len(keys),**effect([vs[(k,method)]-vs[(k,control)] for k in keys],[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys],20261211)))
        save('adverse_quality.csv',adverse);save('adverse_effects.csv',adverse_effects);save('adverse_method_contrasts.csv',method_effects);save('external_GD_runs.csv',follow_external)
        # Repeat the reported 60-second effects after excluding the slower core.
        kept=[r for r in adverse if r['budget_s']==60 and follow_workers[r['fixture']]!=2]
        keys=sorted({r['fixture'] for r in kept});meta={r['fixture']:r for r in kept}
        values={(r['fixture'],r['method'],r['start']):r['common_default_pct'] for r in kept}
        strata=[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys]
        core_effects=[]
        for method in ['M0','M1','RR3','RR_GD']:
            delta=[values[(k,method,'degraded')]-values[(k,method,'default')] for k in keys]
            core_effects.append(dict(analysis='start',start='degraded',method=method,control='default',instances=len(keys),**effect(delta,strata,20261211)))
        for start in ['default','degraded']:
            for method,control in [('RR3','RR_GD'),('RR_GD','M0')]:
                delta=[values[(k,method,start)]-values[(k,control,start)] for k in keys]
                core_effects.append(dict(analysis='method',start=start,method=method,control=control,instances=len(keys),**effect(delta,strata,20261211)))
        save('adverse_core_sensitivity.csv',core_effects)
        em=[]
        for bench,fill,b in sorted({(r['benchmark'],r['fill'],r['budget_s']) for r in follow_external}):
            rs=[r for r in follow_external if (r['benchmark'],r['fill'],r['budget_s'])==(bench,fill,b)]
            em.append(dict(benchmark=bench,fill=fill,budget_s=b,seeds=len(rs),mean_reduction_pct=float(np.mean([r['reduction_pct'] for r in rs])),sd_reduction_pct=float(np.std([r['reduction_pct'] for r in rs],ddof=1))))
        save('external_GD.csv',em)
        severity=[]
        for path in sorted((follow/'starts').glob('*.json')):
            m=read(path);severity.append(dict(fixture=m['fixture'],default_J=m['default_J'],degraded_J=m['J'],drop_pct=m['drop_pct'],target_met=m['target_met'],preparation_s=m['preparation_s']))
        save('adverse_starts.csv',severity);follow_state.update(runs=542,min_drop_pct=min(r['drop_pct'] for r in severity),max_drop_pct=max(r['drop_pct'] for r in severity),mean_drop_pct=float(np.mean([r['drop_pct'] for r in severity])),target_met=sum(r['target_met'] for r in severity))
    report={'all_primary_cases_within_core':473,'core2_cases':sum(v=={2} for v in core.values()),'core_exclusion_classification_changes':changed,'frozen_core_exclusion_changes':sum(r['classification_changed'] for r in sensitivity if r['suite']=='frozen'),'original_start_equal_counts':equal,'followup':follow_state,'inference':'pointwise descriptive; opening order is confounded with seed; reused cases'}
    atomic(OUT/'validation.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
