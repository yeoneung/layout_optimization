"""Verify the zero-SD external G explanation with one-pass replays."""
from pathlib import Path
import csv,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/code'))
from common import read,load_fixture,verify_score,atomic
from completion_search import _reconstruct,_empty_stats
import numpy as np

def main():
    import psutil
    pr=psutil.Process();a=pr.cpu_affinity();pr.cpu_affinity([i for i in a if i>=16] or a)
    ex=ROOT/'experiments';summary=list(csv.DictReader((ex/'reports/external.csv').open(encoding='utf-8')))
    cases=[(r['benchmark'],float(r['fill']),float(r['mean_final_J'])) for r in summary if r['method']=='M0' and float(r['budget_s'])==60 and float(r['sd_reduction_pct'])<1e-9]
    p=read(ex/'protocol.json');jobs=[j for g in p['workers'] for j in g if j['phase']=='external' and j['method']=='M0'];out=[]
    for benchmark,fill,final in cases:
        for job in jobs:
            if job['geometry']!=benchmark or job['fill']!=fill:continue
            problem,meta=load_fixture(ex/job['fixture']);layout=meta['starts']['default']['layout'];initial=meta['starts']['default']['J'];events=[(0.,initial,layout,'initial')];stats=_empty_stats();start=time.perf_counter()
            _reconstruct(problem,layout,'M0',np.random.default_rng(job['search_seed']),start,start+300,events,stats,32,4,1,False)
            value=max(e[1] for e in events);best=max(events,key=lambda e:e[1]);verify_score(problem,best[2],value)
            out.append(dict(benchmark=benchmark,fill=fill,evaluation_seed=job['evaluation_seed'],first_pass_J=value,stored_final_J=final,match=abs(value-final)<1e-7,elapsed_s=time.perf_counter()-start));print(out[-1],flush=True)
    target=ROOT/'analysis/dec11/external_G_first_pass.csv'
    with target.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    atomic(ROOT/'analysis/dec11/external_opening_audit.json',{'cases':len(cases),'one_pass_replays':len(out),'all_final_values_reproduced_in_first_pass':all(r['match'] for r in out),'scope':'Explanatory deterministic-pass replays on efficiency cores, not additional timed search comparisons.'})

if __name__=='__main__':main()
