"""Audit exact job coverage, frozen inputs and a stratified layout recheck."""
from pathlib import Path
import argparse,collections,json,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/code'))
from common import read,sha,digest,execution_hashes,load_fixture,verify_score,atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    import psutil
    task_process=psutil.Process()
    if hasattr(task_process,'cpu_affinity'):
        allowed=task_process.cpu_affinity()
        preferred=[cpu for cpu in allowed if cpu>=16] if psutil.cpu_count()==32 else allowed
        task_process.cpu_affinity(preferred or allowed)
    ex=ROOT/'experiments';protocol=read(ex/'protocol.json');check=dict(protocol);check.pop('protocol_sha256')
    assert digest(check)==protocol['protocol_sha256']
    assert sha(ex/'STUDY_PLAN.md')==protocol['plan_sha256']
    assert execution_hashes()==protocol['execution_sha256']
    assert all(sha(ex/name)==value for name,value in protocol['input_sha256'].items())
    expected={r['id']:r for group in protocol['workers'] for r in group};seen=set();counts=collections.Counter();samples={};hashes={}
    for path in sorted((ex/'results').glob('*/*.json')):
        raw=read(path);identifier=raw['id'];assert identifier in expected and identifier not in seen
        seen.add(identifier);job=expected[identifier]
        assert all(raw[k]==v for k,v in job.items()),identifier
        assert raw['protocol_sha256']==protocol['protocol_sha256']
        assert raw['cpu_id']==protocol['cpu_ids'][raw['worker']]
        assert all(raw['audit'][k] for k in ['independent_feasible','objective_recomputed','non_worsening'])
        assert [float(r['budget_s']) for r in raw['rows']]==protocol['budgets_s']
        assert all(b['J']>=a['J']-1e-8 for a,b in zip(raw['rows'],raw['rows'][1:]))
        assert raw['rows'][0]['J']>=raw['initial_J']-1e-8
        assert raw['stats'].get('max_admitted_event_s',0)<=60+1e-8
        counts[raw['phase']]+=1;hashes[path.relative_to(ROOT).as_posix()]=sha(path)
        group=tuple(raw.get(k) for k in ['phase','suite','geometry','n','fill','method','start'])
        if group not in samples:samples[group]=path
    complete=seen==set(expected)
    if args.require_complete:assert complete,(len(seen),len(expected))
    for path in samples.values():
        raw=read(path);problem,meta=load_fixture(ex/raw['fixture']);final=raw['rows'][-1]
        verify_score(problem,final['layout'],final['J'])
        assert abs(meta['starts'][raw['start']]['J']-raw['initial_J'])<1e-7
    report={'complete':complete,'expected_runs':len(expected),'audited_runs':len(seen),'counts':dict(counts),'frozen_inputs_and_code_unchanged':True,'all_worker_cutoff_audits_passed':True,'independently_rechecked_stratified_final_layouts':len(samples),'sample_rule':'First result in each phase/suite/geometry/size/fill/method/start group; no performance-dependent selection. Every worker already checks all stored cutoffs.','protocol_sha256':protocol['protocol_sha256']}
    atomic(ex/'reports/final_audit.json',report);atomic(ex/'reports/result_sha256.json',hashes)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
