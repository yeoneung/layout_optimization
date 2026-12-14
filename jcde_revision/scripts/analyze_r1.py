"""Read-only R1 reanalysis of archived runs; never reruns or changes search."""
from pathlib import Path
from collections import defaultdict
import csv
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
RAW = None
VENDOR=ROOT/'experiments/vendor/archive'
sys.path.insert(0, str(VENDOR if VENDOR.exists() else REPO / 'code_submission/rl_layout/experiments'))
from extended_protocol import generate_cell
from analyze_extended_study import paired_interval
OUT = ROOT / 'analysis'
OUT.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def key(r):
    return r['geometry'], r['n'], r['fill'], r['instance']

def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main():
    global RAW,OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',required=True,type=Path,help='Root containing the extracted public phase archives (test/test, test_frozen/test, etc.)')
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();RAW=args.data_root.resolve();OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
    timing, rounds, disagreements, normalization, coverage = [], [], [], [], []
    provenance = {}
    for phase in ['test_nonadaptive', 'test_frozen', 'pooled_core']:
        directory = RAW / ('test' if phase == 'pooled_core' else phase) / 'test'
        protocol = read(directory / 'protocol.json')['settings']
        provenance[phase] = {'protocol_sha256': hashlib.sha256((directory/'protocol.json').read_bytes()).hexdigest(),
                             'directory': str(directory), 'run_files': 0}
        inits = [read(p) for p in sorted((directory/'initializations').glob('*.json'))]
        for n in [32, 64, 128, 256]:
            selected = [i for i in inits if i['n'] == n]
            t = [i['initialization_s'] for i in selected]
            coverage.append(dict(phase=phase, n=n, attempted=len(selected), initialized=sum(i['initialized'] for i in selected),
                                 reasons=json.dumps({reason: sum(i.get('reason') == reason for i in selected) for reason in set(i.get('reason') for i in selected) if reason})))
            timing.append(dict(phase=phase, n=n, method='initializer', observations=len(t), median_s=float(np.median(t)), p95_s=float(np.percentile(t,95))))
        bonus = {}
        for cell in protocol['cells']:
            generated = generate_cell(protocol, cell)
            bonus[(cell['geometry'],cell['n'],cell['fill'])] = float(generated['inst'].weights.no_overlap_bonus)
        norm = defaultdict(lambda: defaultdict(list))
        schedules = defaultdict(dict)
        elapsed = defaultdict(list)
        round_data = defaultdict(list)
        directories = [directory] if phase != 'pooled_core' else [directory, RAW/'test_portfolio_pref/test', RAW/'test_alns/test']
        paths = [p for d in directories for p in sorted((d/'runs').glob('*.json')) if any(t in p.name for t in ['_M0_s','_M1_s','_ALNS_','_BANDITP3_','_RR3_s'])]
        seen=set()
        for p in paths:
            r = read(p)
            provenance[phase]['run_files'] += 1
            method, n, fill = r['method'], r['n'], r['fill']
            if method not in ['BANDITP3:8','RR3','M0','M1','ALNS:small_beam','ALNS:alns_c8_b4_t25']:
                continue
            identity=(key(r),method,r['evaluation_seed'])
            if identity in seen: continue
            seen.add(identity)
            # Measured Python-call delay includes post-search output verification.
            elapsed[(n,method)].append(max(0., r['call_wall_s']-60.))
            schedule = [s for s in r['stats'].get('schedule',[]) if s['start_s'] < 60.]
            if schedule:
                schedules[(key(r),r['evaluation_seed'])][method] = [s['mode'] for s in schedule]
                round_data[(n,fill,method)].append((len(schedule),sum(s['start_s']+s['elapsed_s'] <= 60. for s in schedule)))
            b = bonus[(r['geometry'],n,fill)]
            denominator = r['initial_J']-b
            if denominator <= 0:
                raise ValueError('Nonpositive bonus-free initial objective: '+p.name)
            for row in r['rows']:
                if row['budget_s'] in [10.,30.,60.]:
                    norm[(n,fill,row['budget_s'])][(key(r),method)].append((100.*row['improvement']/denominator,100.*row['improvement']/r['initial_J']))
        for (n,method),t in sorted(elapsed.items()):
            timing.append(dict(phase=phase,n=n,method=method,observations=len(t),median_s=float(np.median(t)),p95_s=float(np.percentile(t,95))))
        for (n,fill,method),values in sorted(round_data.items()):
            a=np.array(values)
            rounds.append(dict(phase=phase,n=n,fill=fill,method=method,runs=len(a),mean_started=float(a[:,0].mean()),median_started=float(np.median(a[:,0])),p05_started=float(np.percentile(a[:,0],5)),p95_started=float(np.percentile(a[:,0],95)),mean_completed=float(a[:,1].mean())))
        groups=defaultdict(list)
        for (k,seed),methods in schedules.items():
            if {'BANDITP3:8','RR3'} <= methods.keys():
                a,b=methods['BANDITP3:8'],methods['RR3']; common=min(len(a),len(b))
                groups[(k[1],k[2])].append((sum(x!=y for x,y in zip(a,b)),common,abs(len(a)-len(b))))
        for (n,fill),values in sorted(groups.items()):
            mismatches=sum(v[0] for v in values); common=sum(v[1] for v in values)
            disagreements.append(dict(phase=phase,n=n,fill=fill,paired_runs=len(values),different_ordinal_rounds=mismatches,common_ordinal_rounds=common,fraction_different=mismatches/common,mean_run_fraction=float(np.mean([v[0]/v[1] for v in values])),unpaired_tail_rounds=sum(v[2] for v in values)))
        for (n,fill,budget),table in sorted(norm.items()):
            keys=sorted({k for k,m in table})
            for control in ['M0','M1','ALNS:small_beam','ALNS:alns_c8_b4_t25','RR3']:
                selected=[k for k in keys if (k,'BANDITP3:8') in table and (k,control) in table]
                if not selected: continue
                for metric,index in [('bonus_free',0),('original',1)]:
                    differences=[np.mean([a[index] for a in table[(k,'BANDITP3:8')]])-np.mean([a[index] for a in table[(k,control)]]) for k in selected]
                    strata=[k[0] for k in selected]
                    point,lo,hi=paired_interval(differences,strata,20261209,10000)
                    normalization.append(dict(phase=phase,n=n,fill=fill,budget_s=budget,control=control,metric=metric,instances=len(selected),diff_pp=point,ci_low=lo,ci_high=hi))
        print(phase, provenance[phase]['run_files'], 'runs read',flush=True)
    write('timing.csv',timing); write('rounds.csv',rounds); write('disagreements.csv',disagreements)
    write('normalization.csv',normalization); write('initialization_coverage.csv',coverage)
    provenance['definitions']={'return_delay':'max(0, call_wall_s - 60): includes output assembly and final checks',
        'round_disagreement':'ordinal arm mismatch over min(number of started B rounds, number of started R rounds), paired by instance and evaluation seed; unpaired tails separately counted; descriptive, not causal',
        'bootstrap':'10000 instance-level geometry-stratified paired replicates, seed 20261209; equal geometry weights',
        'initialization':'one observation per attempted instance, including failures, pooled by n; no duplication by method or search seed',
        'normalization':'100*(J-J0)/(J0-beta_max), per instance before seed averaging; beta_max regenerated using unchanged phase protocol'}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')

if __name__ == '__main__': main()
