"""Export small original-phase controls for portable timing-drift comparisons."""
from pathlib import Path
import argparse,csv,json

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);a=p.parse_args()
    import psutil
    task_process=psutil.Process()
    if hasattr(task_process,'cpu_affinity'):
        allowed=task_process.cpu_affinity()
        preferred=[cpu for cpu in allowed if cpu>=16] if psutil.cpu_count()==32 else allowed
        task_process.cpu_affinity(preferred or allowed)
    rows=[]
    for suite,phase in [('development','test_nonadaptive'),('frozen','test_frozen')]:
        for path in sorted((a.data_root/phase/'test/runs').glob('*_M0_s*.json')):
            raw=json.loads(path.read_text(encoding='utf-8'))
            for r in raw['rows']:
                if float(r['budget_s']) not in [10,30,60]:continue
                rows.append(dict(suite=suite,geometry=raw['geometry'],n=raw['n'],fill=raw['fill'],instance=raw['instance'],evaluation_seed=raw['evaluation_seed'],budget_s=r['budget_s'],original_pct=r['improvement_pct'],J=r['J'],initial_J=raw['initial_J'],archive_phase=phase))
    assert rows,'No archived M0 controls found'
    with (ROOT/'analysis/archive_M0_controls.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Archived M0 rows:',len(rows))

if __name__=='__main__':main()
