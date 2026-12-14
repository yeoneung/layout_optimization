"""Shared data, hashing, verification and frozen imports for the added study."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
for variable in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[variable]='1'
sys.path.insert(0,str(ROOT/'vendor/archive'))
sys.path.insert(0,str(ROOT/'vendor/portfolio'))
import numpy as np
from core import InstanceBatch,Weights
from completion_search import LayoutProblem
from layout_verifier import verify_complete_layout

ARRAYS=['w','h','adj','gw','gh','edge_side','edge_bottom','edge_top','type_id']
CPUS=[0,2,4,6,8,10,12,14]
BUDGETS=[0.,.1,.3,1.,3.,10.,30.,60.]

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def seed(*parts):return int(digest(parts)[:12],16)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
    for attempt in range(40):
        try:temporary.replace(path);return
        except PermissionError:
            if attempt==39:raise
            time.sleep(.25)

def save_fixture(path,inst,metadata,flow=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={key:getattr(inst,key) for key in ARRAYS}
    if flow is not None:arrays['flow']=flow
    arrays['weights_json']=np.array(json.dumps(inst.weights.__dict__))
    np.savez_compressed(path,**arrays)
    atomic(path.with_suffix('.json'),metadata)

def load_fixture(path):
    path=Path(path)
    with np.load(path,allow_pickle=False) as z:
        inst=InstanceBatch(**{key:z[key] for key in ARRAYS},weights=Weights(**json.loads(str(z['weights_json']))))
        flow=z['flow'] if 'flow' in z.files else None
    if flow is None:
        if 'flow_objective' in sys.modules:sys.modules['flow_objective'].deactivate()
        problem=LayoutProblem(inst)
    else:
        import flow_objective
        flow_objective.activate()
        problem=flow_objective.FlowLayoutProblem(inst,flow)
    return problem,read(path.with_suffix('.json'))

def independent_check(problem,layout):
    """Pairwise coordinate audit, separately from the native occupancy verifier."""
    layout=[tuple(map(int,p)) for p in layout]
    if len(layout)!=problem.n or {p[0] for p in layout}!=set(range(problem.n)):return False
    for index,(i,y,x) in enumerate(layout):
        if x<0 or y<0 or x+int(problem.iw[i])>problem.gw or y+int(problem.ih[i])>problem.gh:return False
        for j,v,u in layout[index+1:]:
            if x<u+int(problem.iw[j]) and u<x+int(problem.iw[i]) and y<v+int(problem.ih[j]) and v<y+int(problem.ih[i]):return False
    return True

def verify_score(problem,layout,expected=None):
    if not independent_check(problem,layout):raise ValueError('Independent rectangle audit failed')
    if not verify_complete_layout(problem.iw,problem.ih,problem.gw,problem.gh,layout).valid:raise ValueError('Native verifier rejected layout')
    value=problem.score(layout)
    if expected is not None and abs(value-expected)>max(1e-8,abs(value)*1e-11):raise ValueError('Objective mismatch')
    return float(value)

def execution_hashes():
    files=[ROOT/'code'/n for n in ['common.py','portfolio_ablation.py','run_study.py']]
    files += list((ROOT/'vendor').rglob('*.py'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
