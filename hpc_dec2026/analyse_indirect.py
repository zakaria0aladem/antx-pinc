# Analysis of the indirect study (job run 2026-12-19): prints every table used in the summary
import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
t=pd.read_csv('results_indirect_full/dec2026_indirect_results.csv',low_memory=False)
TR={'attitude doublets':['attitude doublets'],'position steps':['position steps'],'position chirp':['position chirp'],'velocity doublets':['velocity doublets'],'all mixed':['attitude doublets','position steps','position chirp','velocity doublets']}
n=t[(t.dof==2)&t.kind.isin(['net','classical'])&t.setup.isin(['in the loop (setpoint in)','direct (logged M in)'])].copy()
n['newin']=[(te not in TR[tr]) and not te.startswith('validation') for tr,te in zip(n.train,n.test)]
n['val']=n.test.str.startswith('validation')
# per model, setup: mean over train sets (single-type) of new-input VAF, and validation VAF
def agg(d):
    return pd.Series(dict(pitch=d.VAF_pitch.mean(), x=d.VAF_x.mean()))
single=n[n.train!='all mixed']
A=single[single.newin].groupby(['setup','model','seed']).apply(agg).groupby(['setup','model']).agg(['mean','std']).round(1)
print('NEW INPUT TYPES (single-type training), mean over seeds'); print(A)
V=n[n.val&(n.train=='all mixed')].groupby(['setup','model','test','seed'])[['VAF_pitch','VAF_x']].mean().groupby(['setup','model','test']).agg(['mean','std']).round(1)
print('VALIDATION, all mixed'); print(V.to_string())
L='in the loop (setpoint in)'
v=t[t.test.astype(str).str.startswith('validation')&(t.setup==L)]
s=v[v.kind=='sparse'].groupby(['n_pairs','model','seed'])[['VAF_pitch','VAF_x']].mean().groupby(['n_pairs','model']).agg(['mean','std']).round(1)
print('SPARSE (2-DOF all mixed, mean of 3 validation flights, loop)'); print(s)
z=v[v.kind=='noise'].groupby(['noise','model','seed'])[['VAF_pitch','VAF_x']].mean().groupby(['noise','model']).agg(['mean','std']).round(1)
print('NOISE'); print(z)
# horizon, all mixed, validation, loop
h=[c for c in t.columns if c.startswith('rmse_pitch_deg_')]; hx=[c for c in t.columns if c.startswith('rmse_x_cm_')]
a=v[(v.kind.isin(['net','classical']))&(v.dof==2)&(v.train=='all mixed')]
print('HORIZON pitch deg (2-DOF, all mixed, validation mean)'); print(a.groupby('model')[h+hx].mean().round(2).to_string())
print('LONG'); print(a.groupby(['model','test'])[['VAF_long_pitch','VAF_long_x']].mean().unstack().round(1).to_string())
d=t[t.kind=='delay']
g=d.groupby(['dof','train','seed']).tau_ms.first().groupby(['dof','train']).describe()[['mean','std','min','max']].round(1); print('DELAY'); print(g)
print(d[d.test.astype(str).str.startswith('V')].groupby(['dof','train','test']).VAF.agg(['mean','std']).round(1))
print(d.groupby(['dof','train'])[['k','cd','mu','b']].mean().round(2))
# 1-DOF
o=t[(t.dof==1)&t.kind.isin(['net','classical'])&t.setup.isin(['in the loop (setpoint in)','direct (logged M in)'])]
print('1-DOF'); print(o.groupby(['train','setup','model','test']).VAF_pitch.mean().unstack().round(0).to_string())
c=t[t.model=='controller']; 
for _,r in c.iterrows(): print(r.dof, r.train, r.constants[:400])
