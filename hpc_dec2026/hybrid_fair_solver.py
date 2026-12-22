# Fairness check for item 19: the solver refitted on exactly the windows and errors the hybrid was trained on
import json, sys; sys.argv = [sys.argv[0]]
import hybrid_pitch as Y, numpy as np
from multiprocessing import Pool
H=Y.H
def job(a):
    t,loop=a; Y.torch.set_num_threads(1); D=Y.windows(t); c0={**Y.IND[t]['pitch'],**Y.IND[t]['cart']}
    b=[H.solver_id(D,'all measured',loop,None,s,nfev=60) for s in (None,c0)]
    c,i=min(b,key=lambda r:r[1]['cost'])
    return dict(train=t,trained='loop' if loop else 'M in',c=c,cost=[x[1]['cost'] for x in b],mse=2*i['cost']/(len(D['x'])*400),**Y.score(Y.I.series_solver(*H.split(c)),t))
if __name__=='__main__':
    R=[]
    with Pool(4) as p,open('results_items_18_19/results_hybrid_fair_solver.jsonl','w') as f:
        for r in p.imap_unordered(job,[(t,l) for l in(False,True) for t in Y.TYPES]):
            f.write(json.dumps(r)+'\n');f.flush();R.append(r)
            print(r['train'],r['trained'],'mse %.3f'%r['mse'],np.round(r['cost']),{k:round(v,1) for k,v in r['c'].items()},flush=True)
    for m in('M in','loop'):
        for k in('new types loop','validation loop','new types direct','validation direct'):
            print(m,k,{a:round(np.mean([r[k][a] for r in R if r['trained']==m]),2) for a in r[k]},[round(r[k]['VAF_pitch']) for r in R if r['trained']==m])
