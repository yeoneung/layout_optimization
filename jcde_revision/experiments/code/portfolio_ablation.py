"""Change only the selected operator tuple / prespecified D allowance rule."""
from common import *
import methods_ext as original
from repair_baseline import run_adaptive_repair

BASE_POLICY=original._Policy
P=('M1',4);G=('M0',None);D=('ALNS',None)
ARMS={'RR_PD':(P,D),'RR_GD':(G,D),'D_REPLAY':(D,),
      'RR3':(P,G,D),'RR3_ORDER':(P,G,D),
      'RR_PD_REPLAY':(P,D),'RR_GD_REPLAY':(G,D),'RR3_REPLAY':(P,G,D)}

class FixedPolicy(BASE_POLICY):
    def __init__(self,spec,start,rng,arms,replay):
        super().__init__({'kind':'RR3','value':None},start,rng)
        self.arms=arms;self.replay=replay;self.selected_d=0;self.requested_d=[]
    def choose(self,iteration,now):
        arm=self.arms[iteration%len(self.arms)]
        if arm[0]=='ALNS':self.selected_d+=1
        return arm
    def alns_round_seconds(self):
        if self.replay:
            value=float(self.replay[min(self.selected_d-1,len(self.replay)-1)])
        else:value=super().alns_round_seconds()
        value=max(.05,value);self.requested_d.append(value);return value

def run(problem,layout,method,budgets,evaluation_seed,search_seed,replay=None,instance_index=0,initial_value=None):
    initial_value=verify_score(problem,layout,initial_value)
    previous=original._Policy;policies=[]
    arms=ARMS.get(method)
    if arms:
        order=(instance_index+evaluation_seed)%len(arms)
        rotated=arms[order:]+arms[:order]
        def factory(spec,start,rng):
            policy=FixedPolicy(spec,start,rng,rotated,replay if method.endswith('REPLAY') else None)
            policies.append(policy);return policy
        original._Policy=factory
    started=time.perf_counter();cpu_started=time.process_time()
    try:
        if method=='ALNS':output=run_adaptive_repair(problem,layout,budgets,search_seed,'small_beam',initial_value=initial_value)
        else:output=original.run_anytime_ext(problem,layout,'RR3' if arms else method,budgets,seed=search_seed,kappa=32,completion_tries=1,initial_value=initial_value)
    finally:original._Policy=previous
    call_cpu=time.process_time()-cpu_started;call_wall=time.perf_counter()-started
    output['method']=method;output['call_wall_s']=call_wall
    output['search_call_cpu_s']=call_cpu
    output['starting_order']=[p[0] for p in rotated] if arms else [method]
    if policies:
        d_rows=[row for row in output['stats']['schedule'] if row['mode']=='ALNS']
        assert len(d_rows)==len(policies[0].requested_d)
        for row,seconds in zip(d_rows,policies[0].requested_d):row['requested_s']=seconds
    audit_start=time.perf_counter();last=initial_value
    for row in output['rows']:
        verify_score(problem,row['layout'],row['J'])
        if row['J']<last-1e-8:raise ValueError('Nonmonotone anytime result')
        last=row['J']
    if output['stats'].get('max_admitted_event_s',0)>max(budgets)+1e-8:raise ValueError('Late event admitted')
    output['audit']={'independent_feasible':True,'objective_recomputed':True,'non_worsening':True,'seconds':time.perf_counter()-audit_start}
    return output
