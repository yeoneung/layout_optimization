"""Reproduce the archived add-D contrasts and round-gain attribution."""
from pathlib import Path
import argparse
import csv
import json
import sys
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor/archive'))
import numpy as np
from analyze_extended_study import paired_interval

def load(path):return json.loads(path.read_text(encoding='utf-8'))
def write(name,rows):
    with (ROOT/'analysis'/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def identity(raw):return raw['geometry'],raw['n'],raw['fill'],raw['instance']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',type=Path,required=True);args=parser.parse_args()
    import psutil
    task_process=psutil.Process()
    if hasattr(task_process,'cpu_affinity'):
        allowed=task_process.cpu_affinity()
        preferred=[cpu for cpu in allowed if cpu>=16] if psutil.cpu_count()==32 else allowed
        task_process.cpu_affinity(preferred or allowed)
    values=defaultdict(lambda:defaultdict(list));attribution=defaultdict(list);post=defaultdict(list);round_counts=defaultdict(list);timings=defaultdict(list)
    credit_errors=[]
    selections=[('test',['_INTERLEAVE_s','_BANDIT2_8_s']),('test_portfolio_pref',['_BANDITP3_8_s']),('test_nonadaptive',['_RR3_s','_BANDITP3_8_s'])]
    for phase,tokens in selections:
        paths=[p for p in sorted((args.data_root/phase/'test/runs').glob('*.json')) if any(t in p.name for t in tokens)]
        for path in paths:
            raw=load(path);key=identity(raw);method=raw['method'];name=method+'@'+phase
            for row in raw['rows']:
                if row['budget_s'] in [10,30,60]:values[(key,row['budget_s'])][name].append(float(row['improvement_pct']))
            if phase=='test_portfolio_pref':
                meta=load(ROOT/'experiments/fixtures/development'/(f'{key[0]}_n{key[1]}_f{round(key[2]*100)}_i000.json'))
                scale_a=scale_b=1e-9;error=0.
                for step in raw['stats']['schedule']:
                    numerator=100*step['gain']/max(step['elapsed_s'],1e-6)
                    a=numerator/raw['initial_J'];b=numerator/(raw['initial_J']-meta['beta_max'])
                    scale_a=max(scale_a,a);scale_b=max(scale_b,b);error=max(error,abs(a/scale_a-b/scale_b))
                credit_errors.append(error)
            if method=='RR3':
                rows=[s for s in raw['stats']['schedule'] if s['start_s']<60];total=sum(s['gain'] for s in rows)
                assert abs(total-(raw['rows'][-1]['J']-raw['initial_J']))<1e-7
                modes=['M1','M0','ALNS'];cell=key[1:3]
                round_counts[cell].append(len(rows))
                if total>1e-12:attribution[cell].append([sum(s['gain'] for s in rows if s['mode']==m)/total for m in modes])
                later=[s for s in rows if s['iteration']>=3];gain=sum(s['gain'] for s in later)
                if gain>1e-12:post[cell].append([sum(s['gain'] for s in later if s['mode']==m)/gain for m in modes])
                timings[cell].append([sum(max(0,min(60,s['start_s']+s['elapsed_s'])-s['start_s']) for s in rows if s['mode']==m)/60 for m in modes])
        print(phase,len(paths),'records',flush=True)
    pairs=[('PORT3-R minus INTL','RR3@test_nonadaptive','INTERLEAVE@test'),('PORT3-B minus CAPB2','BANDITP3:8@test_portfolio_pref','BANDIT2:8@test'),('matched PORT3-B minus CAPB2','BANDITP3:8@test_nonadaptive','BANDIT2:8@test')]
    contrasts=[]
    for n in [32,64,128,256]:
        for fill in [.9,.95]:
            for budget in [10,30,60]:
                for label,a,b in pairs:
                    keys=sorted(k for k,t in values if t==budget and k[1:3]==(n,fill) and a in values[(k,t)] and b in values[(k,t)])
                    delta=[np.mean(values[(k,budget)][a])-np.mean(values[(k,budget)][b]) for k in keys]
                    point,lo,hi=paired_interval(delta,[k[0] for k in keys],20261209,10000)
                    contrasts.append(dict(n=n,fill=fill,budget_s=budget,contrast=label,instances=len(keys),diff_pp=point,ci_low=lo,ci_high=hi,run_phases=a.split('@')[1]+' vs '+b.split('@')[1]))
    rows=[]
    for cell in sorted(round_counts):
        gains=np.mean(attribution[cell],axis=0);times=np.mean(timings[cell],axis=0);later=np.mean(post[cell],axis=0) if post[cell] else [None]*3
        row=dict(n=cell[0],fill=cell[1],runs=len(round_counts[cell]),mean_started_rounds=float(np.mean(round_counts[cell])),positive_gain_runs=len(attribution[cell]),positive_post_cycle_runs=len(post[cell]))
        for i,m in enumerate(['P4','G','D']):row[m+'_gain_share']=float(gains[i]);row[m+'_time_share']=float(times[i]);row[m+'_post_cycle_gain_share']=float(later[i]) if later[i] is not None else None
        rows.append(row)
    norm=list(csv.DictReader((ROOT/'analysis/normalization.csv').open(encoding='utf-8')));table=defaultdict(dict)
    classify=lambda r:'positive' if float(r['ci_low'])>0 else ('negative' if float(r['ci_high'])<0 else 'unresolved')
    for r in norm:table[tuple(r[k] for k in ['phase','n','fill','budget_s','control'])][r['metric']]=r
    changed=[k for k,v in table.items() if classify(v['original'])!=classify(v['bonus_free'])]
    write('add_D_contrasts.csv',contrasts);write('RR3_gain_attribution.csv',rows)
    report={'bootstrap_seed':20261209,'bootstrap_replicates':10000,'normalization_pairs_checked':len(table),'normalization_classification_changes':len(changed),'normalization_changed_keys':changed,
      'add_D_60s_positive_cells':{label:sum(r['contrast']==label and r['budget_s']==60 and r['ci_low']>0 for r in contrasts) for label,_,_ in pairs},
      'credit_normalization_runs_checked':len(credit_errors),'maximum_credit_normalization_difference':max(credit_errors),
      'attribution_interpretation':'Per-run shares then equal-run cell means; path dependent, not ablation; post-cycle conditions on positive gain at iteration >=3; time shares clipped to 60 seconds.'}
    (ROOT/'analysis/archive_additions_validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    for r in rows:print(r['n'],r['fill'],'gain',[round(r[m+'_gain_share'],3) for m in ['P4','G','D']],'later',[round(r[m+'_post_cycle_gain_share'],3) if r[m+'_post_cycle_gain_share'] is not None else None for m in ['P4','G','D']],'count',r['positive_post_cycle_runs'])

if __name__=='__main__':main()
