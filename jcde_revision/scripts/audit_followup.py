"""Audit the separate follow-up without altering its frozen inputs."""
from pathlib import Path
import json,sys,collections
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/code'))
from common import read,sha,digest,execution_hashes,load_fixture,verify_score,atomic

def main():
    import psutil
    pr=psutil.Process();allowed=pr.cpu_affinity();pr.cpu_affinity([i for i in allowed if i>=16] or allowed)
    follow=ROOT/'experiments_followup';p=read(follow/'protocol.json');q=dict(p);q.pop('protocol_sha256')
    assert digest(q)==p['protocol_sha256'] and sha(follow/'run.py')==p['runner_sha256'] and sha(follow/'PLAN.md')==p['plan_sha256']
    assert execution_hashes()==p['original_execution_sha256']
    assert all(sha(follow/name)==value for name,value in p['start_sha256'].items())
    expected={j['id']:j for group in p['workers'] for j in group};seen=set();layouts=0;groups=collections.defaultdict(set);hashes={}
    for path in sorted((follow/'results').glob('*/*.json')):
        raw=read(path);identifier=raw['id'];assert identifier in expected and identifier not in seen;seen.add(identifier)
        assert all(raw[k]==v for k,v in expected[identifier].items()) and raw['protocol_sha256']==p['protocol_sha256']
        assert raw['cpu_id']==p['cpu_ids'][raw['worker']]
        problem,meta=load_fixture(ROOT/'experiments'/raw['fixture']);last=raw['initial_J']
        for row in raw['rows']:
            value=verify_score(problem,row['layout'],row['J']);assert value>=last-1e-8;last=value;layouts+=1
        assert raw['stats'].get('max_admitted_event_s',0)<=60+1e-8
        groups[(raw['phase'],raw['fixture'])].add(raw['worker']);hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    assert seen==set(expected) and len(seen)==542 and all(len(v)==1 for v in groups.values())
    atomic(follow/'reports/result_sha256.json',hashes)
    atomic(follow/'reports/audit.json',{'runs':len(seen),'all_cutoff_layouts_independently_verified':layouts,'frozen_inputs_unchanged':True,'all_method_start_seed_pairs_within_core':True,'protocol_sha256':p['protocol_sha256']})
    print('Follow-up audit:',len(seen),'runs,',layouts,'stored cutoffs independently checked.')

if __name__=='__main__':main()
