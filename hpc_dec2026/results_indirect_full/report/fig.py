import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=pd.read_csv('results_indirect_full/dec2026_indirect_results.csv',low_memory=False)
L='in the loop (setpoint in)'
TR={'attitude doublets':['attitude doublets'],'position steps':['position steps'],'position chirp':['position chirp'],'velocity doublets':['velocity doublets'],'all mixed':[]}
n=t[(t.dof==2)&t.kind.isin(['net','classical'])&(t.setup==L)&(t.train!='all mixed')].copy()
n=n[[(te not in TR[tr]) and not te.startswith('validation') for tr,te in zip(n.train,n.test)]]
M=[('solver (indirect constants)','Solver\n(indirect)','0.55'),('solver (output-error constants)','Solver\n(output error)','0.75'),('PINC (indirect constants)','PINC\n(indirect)','#1f5fa8'),('ChainNet PINC (indirect constants)','ChainNet\nPINC','#6a9fd8'),('FNN','FNN','#c0392b'),('ChainNet FNN','ChainNet\nFNN','#e88b7f')]
fig,ax=plt.subplots(1,3,figsize=(13,3.6))
for i,(m,lab,c) in enumerate(M):
    s=n[n.model==m].groupby('seed').VAF_pitch.mean()
    ax[0].bar(i,s.mean(),yerr=s.std() if len(s)>1 else 0,color=c,capsize=3)
ax[0].set_xticks(range(len(M))); ax[0].set_xticklabels([m[1] for m in M],fontsize=8); ax[0].set_ylabel('pitch VAF (%)'); ax[0].set_title('New input types, in the loop',fontsize=10); ax[0].set_ylim(0,100)
v=t[t.test.astype(str).str.startswith('validation')&(t.setup==L)]
for m,c,lab in [('PINC (indirect constants)','#1f5fa8','PINC (indirect)'),('FNN','#c0392b','FNN')]:
    ks=[8,20,75,300]; mu=[v[(v.kind=='sparse')&(v.n_pairs==k)&(v.model==m)].groupby('seed').VAF_pitch.mean() for k in ks]
    ax[1].errorbar(ks,[a.mean() for a in mu],yerr=[a.std() for a in mu],marker='o',color=c,label=lab,capsize=3)
    fr=[0,5,20]; base=t[(t.dof==2)&(t.train=='all mixed')&(t.kind=='net')&(t.setup==L)&t.test.str.startswith('validation')&(t.model==m)].groupby('seed').VAF_pitch.mean()
    z=[base]+[v[(v.kind=='noise')&(v.noise==f/100)&(v.model==m)].groupby('seed').VAF_pitch.mean() for f in fr[1:]]
    ax[2].errorbar(fr,[a.mean() for a in z],yerr=[a.std() for a in z],marker='o',color=c,label=lab,capsize=3)
for m,c,lab in [('solver (indirect constants)','0.55','Solver (indirect)')]:
    base=t[(t.dof==2)&(t.train=='all mixed')&(t.kind=='classical')&(t.setup==L)&t.test.str.startswith('validation')&(t.model==m)].VAF_pitch.mean()
    z=[base]+[v[(v.kind=='noise')&(v.noise==f/100)&(v.model==m)].VAF_pitch.mean() for f in [5,20]]
    ax[2].plot([0,5,20],z,marker='s',color=c,label=lab)
ax[1].set_xscale('log'); ax[1].set_xticks([8,20,75,300]); ax[1].set_xticklabels(['8','20','75','300']); ax[1].set_xlabel('training examples'); ax[1].set_title('Few data (validation flights)',fontsize=10); ax[1].set_ylim(0,100); ax[1].legend(fontsize=8)
ax[2].set_xlabel('added noise (% of signal spread)'); ax[2].set_title('Noise (validation flights)',fontsize=10); ax[2].set_ylim(0,100); ax[2].legend(fontsize=8)
for a in ax: a.spines[['top','right']].set_visible(False)
plt.tight_layout(); plt.savefig('/tmp/rep/fig_main.png',dpi=200)
