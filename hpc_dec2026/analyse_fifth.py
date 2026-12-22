# Tables of the fifth study (items 16, 17, 10). The mass rows are left out: they were trained on flights with a bad mass position (use dec2026_mass.py).
# Run: python analyse_fifth.py <dec2026_fifth_results.csv> > results_fifth_full/all_tables.txt
import json, sys
import pandas as pd,numpy as np
pd.set_option('display.width',250,'display.max_rows',500,'display.max_columns',40,'display.max_colwidth',70)
t=pd.read_csv(sys.argv[1],low_memory=False)
print(t.shape,t.id.nunique(),t.id.str.startswith('ERROR').sum(),t.groupby('kind').id.nunique().to_dict());print(list(t.columns))
f=t[t.kind=='fair_sparse'];print(f.groupby(['model','n_pairs']).seed.nunique().unstack())
f=f.assign(val=f.test.str.startswith('validation'))
for s in f.setup.unique():
  for v in ['VAF_pitch','VAF_x','VAF_long_pitch']:
    g=f[(f.setup==s)&f.val].groupby(['model','n_pairs','seed'])[v].mean()
    a=g.groupby(['model','n_pairs']).agg(['mean','std','median','min']).round(1)
    print(s,v);print(a.unstack().to_string())
g=f[f.val&f.setup.str.startswith('in')].groupby(['test','model','n_pairs']).VAF_pitch.mean().unstack().round(0);print(g.to_string())
f=t[(t.kind=='fair_sparse')&t.setup.str.startswith('in')&t.test.str.startswith('validation')]
p=f.groupby(['n_pairs','seed','model']).VAF_pitch.mean().unstack()
A='PINC wide (indirect constants from the same few points)';B='solver (indirect, few points)';C='solver (direct output error, few points)';D='PINC wide (learns its constants)'
for n,g in p.groupby(level=0): print(n,'PINCind>solver ind',(g[A]>g[B]).sum(),'| PINCind>solver dir',(g[A]>g[C]).sum(),'| PINClearn>solver dir',(g[D]>g[C]).sum(),'| PINClearn>solver ind',(g[D]>g[B]).sum(),'mean diff %.1f'%(g[A]-g[B]).mean())
for k in ('hidden','large'):
  h=t[t.kind==k].copy(); h['g']=np.where(h.test.str.startswith('validation'),'val',np.where(h.test.str.startswith('large'),'large','train type'))
  for (d,s),q in h.groupby(['dof','setup']):
    print('=====',k,d,s,q.train.unique())
    cols=['VAF_pitch']+(['VAF_x'] if d==2 else [])
    for tr,qq in q.groupby('train'):
      for v in cols:
        a=qq.pivot_table(index='model',columns='test',values=v,aggfunc='mean').round(0); sd=qq.pivot_table(index='model',columns='test',values=v,aggfunc='std').round(0)
        a.columns=[c[:22] for c in a.columns]; print(tr,v);print(a.to_string())
        m=qq.groupby(['g','model','seed'])[v].mean().groupby(['model','g']).agg(['mean','std']).round(1).unstack();print(m.to_string())
  for (tr,m),q in h[h.constants.notna()].groupby(['train','model']):
    c=pd.DataFrame([json.loads(x) for x in q.drop_duplicates('id').constants]); 
    c=pd.concat([pd.json_normalize(c[x].dropna()) if x in('pitch','cart') else c[[x]] for x in c],axis=1); print(tr[:30],q.dof.unique(),m,{k2:(round(c[k2].mean(),2),round(c[k2].std(),2)) for k2 in c})
