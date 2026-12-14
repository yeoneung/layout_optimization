"""Reproduce paired numerical contrasts from the two compact supplements."""
from pathlib import Path
import collections,csv,json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor/archive'))
from analyze_extended_study import paired_interval
import numpy as np

def main():
    checked_hashes=0
    for manifest in ROOT.glob('MANIFEST_*.json'):
        for relative,expected_hash in json.loads(manifest.read_text(encoding='utf-8')).items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected_hash,relative
            checked_hashes+=1
    cache=json.loads((ROOT/'experiments/reports/run_index.json').read_text(encoding='utf-8'))
    expected=list(csv.DictReader((ROOT/'experiments/reports/contrasts.csv').open(encoding='utf-8')))
    errors=[]
    for row in expected:
        values=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in cache.values():
            if r['phase']!=row['phase'] or r['suite']!=row['suite'] or r['n']!=int(row['n']) or r['fill']!=float(row['fill']) or r['method'] not in [row['method'],row['control']]:continue
            key=(r['geometry'],r['instance']);b=str(float(row['budget_s']));J=r['rows'][b]
            v=J if row['metric']=='absolute_J' else 100*(J-r['initial_J'])/(r['initial_J'] if row['metric']=='original_pct' else r['initial_J']-r['beta_max'])
            values[key][r['method']].append(v)
        keys=sorted(values);delta=[np.mean(values[k][row['method']])-np.mean(values[k][row['control']]) for k in keys]
        p,lo,hi=paired_interval(delta,[k[0] for k in keys],20261209,10000)
        errors.extend([abs(p-float(row['diff'])),abs(lo-float(row['ci_low'])),abs(hi-float(row['ci_high']))])
    start_count=0
    start_target=ROOT/'analysis/dec11/original_start_effects.csv'
    if start_target.exists():
        for row in csv.DictReader(start_target.open(encoding='utf-8')):
            values=collections.defaultdict(list);meta={}
            for r in cache.values():
                if r['phase']=='initialization' and r['method']==row['method'] and r['default_J'] is not None and r['start'] in ['default',row['start']]:values[(r['fixture'],r['start'])].append(r['rows']['60.0']);meta[r['fixture']]=r
            keys=sorted(meta);delta=[100*(np.mean(values[(k,row['start'])])-np.mean(values[(k,'default')]))/(meta[k]['default_J']-meta[k]['beta_max']) for k in keys]
            p,lo,hi=paired_interval(delta,[meta[k]['geometry'] for k in keys],20261209,10000)
            errors.extend([abs(p-float(row['diff'])),abs(lo-float(row['ci_low'])),abs(hi-float(row['ci_high']))]);start_count+=1
    follow_count=0;external_count=0;method_count=0;core_count=0
    follow_file=ROOT/'experiments_followup/reports/run_index.json'
    if follow_file.exists() and (ROOT/'analysis/dec11/adverse_effects.csv').exists():
        follow=json.loads(follow_file.read_text(encoding='utf-8'));targets=list(csv.DictReader((ROOT/'analysis/dec11/adverse_effects.csv').open(encoding='utf-8')))
        for row in targets:
            groups=collections.defaultdict(list);meta={}
            for r in follow.values():
                if r['phase']=='adverse' and r['method']==row['method']:
                    groups[(r['fixture'],r['start'])].append(r['rows'][str(float(row['budget_s']))]);meta[r['fixture']]=r
            keys=sorted(meta);delta=[]
            for k in keys:
                r=meta[k];d=r['default_J'];denom=d-r['beta_max'];delta.append(100*(np.mean(groups[(k,'degraded')])-np.mean(groups[(k,'default')]))/denom)
            strata=[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys]
            p,lo,hi=paired_interval(delta,strata,20261211,10000)
            errors.extend([abs(p-float(row['diff'])),abs(lo-float(row['ci_low'])),abs(hi-float(row['ci_high']))]);follow_count+=1
        for row in csv.DictReader((ROOT/'analysis/dec11/external_GD.csv').open(encoding='utf-8')):
            rs=[r for r in follow.values() if r['phase']=='external_GD' and r['geometry']==row['benchmark'] and r['fill']==float(row['fill'])]
            values=[100*(r['rows'][str(float(row['budget_s']))]-r['initial_J'])/r['initial_cost'] for r in rs]
            errors.extend([abs(float(np.mean(values))-float(row['mean_reduction_pct'])),abs(float(np.std(values,ddof=1))-float(row['sd_reduction_pct']))]);external_count+=1
        for row in csv.DictReader((ROOT/'analysis/dec11/adverse_method_contrasts.csv').open(encoding='utf-8')):
            groups=collections.defaultdict(list);meta={}
            for r in follow.values():
                if r['phase']=='adverse' and r['start']==row['start'] and r['method'] in [row['method'],row['control']]:groups[(r['fixture'],r['method'])].append(r['rows'][str(float(row['budget_s']))]);meta[r['fixture']]=r
            keys=sorted(meta);delta=[100*(np.mean(groups[(k,row['method'])])-np.mean(groups[(k,row['control'])]))/(meta[k]['default_J']-meta[k]['beta_max']) for k in keys]
            p,lo,hi=paired_interval(delta,[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys],20261211,10000)
            errors.extend([abs(p-float(row['diff'])),abs(lo-float(row['ci_low'])),abs(hi-float(row['ci_high']))]);method_count+=1
        core_file=ROOT/'analysis/dec11/adverse_core_sensitivity.csv'
        if core_file.exists():
            protocol=json.loads((ROOT/'experiments_followup/protocol.json').read_text(encoding='utf-8'))
            excluded={j['fixture'] for j in protocol['workers'][2] if j['phase']=='adverse'}
            for row in csv.DictReader(core_file.open(encoding='utf-8')):
                groups=collections.defaultdict(list);meta={}
                for r in follow.values():
                    if r['phase']!='adverse' or r['fixture'] in excluded:continue
                    if row['analysis']=='start' and r['method']!=row['method']:continue
                    if row['analysis']=='method' and (r['start']!=row['start'] or r['method'] not in [row['method'],row['control']]):continue
                    groups[(r['fixture'],r['method'],r['start'])].append(r['rows']['60.0']);meta[r['fixture']]=r
                keys=sorted(meta)
                if row['analysis']=='start':delta=[100*(np.mean(groups[(k,row['method'],'degraded')])-np.mean(groups[(k,row['method'],'default')]))/(meta[k]['default_J']-meta[k]['beta_max']) for k in keys]
                else:delta=[100*(np.mean(groups[(k,row['method'],row['start'])])-np.mean(groups[(k,row['control'],row['start'])]))/(meta[k]['default_J']-meta[k]['beta_max']) for k in keys]
                p,lo,hi=paired_interval(delta,[f"{meta[k]['n']}_{meta[k]['fill']}_{meta[k]['geometry']}" for k in keys],20261211,10000)
                errors.extend([abs(p-float(row['diff'])),abs(lo-float(row['ci_low'])),abs(hi-float(row['ci_high']))]);core_count+=1
    report={'file_hashes_checked':checked_hashes,'original_contrasts_recomputed':len(expected),'original_start_effects_recomputed':start_count,'followup_paired_effects_recomputed':follow_count,'followup_method_contrasts_recomputed':method_count,'followup_core_effects_recomputed':core_count,'external_GD_summaries_recomputed':external_count,'maximum_numeric_error':max(errors),'passed':max(errors)<1e-8,'scope':'Numerical reanalysis from seed-level data; independent geometry re-audit requires the separate full raw-layout archive.'}
    if (ROOT/'revision_assets').exists():(ROOT/'revision_assets/compact_reproduction.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
