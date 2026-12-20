import pandas as pd, numpy as np, json
t=pd.read_csv('results_indirect_full/dec2026_indirect_results.csv',low_memory=False)
L,D='in the loop (setpoint in)','direct (logged M in)'
TR={'attitude doublets':['attitude doublets'],'position steps':['position steps'],'position chirp':['position chirp'],'velocity doublets':['velocity doublets'],'all mixed':['attitude doublets','position steps','position chirp','velocity doublets']}
ORDER=['solver (indirect constants)','solver (output-error constants)','solver (inverse-PINN constants)','PINC (indirect constants)','PINC (output-error constants)','PINC (inverse-PINN constants)','PINC (learns its constants)','ChainNet PINC (indirect constants)','FNN','ChainNet FNN']
SHORT={'solver (indirect constants)':'Solver (indirect consts.)','solver (output-error constants)':'Solver (output-error consts.)','solver (inverse-PINN constants)':'Solver (inverse-PINN consts.)','PINC (indirect constants)':'PINC (indirect consts.)','PINC (output-error constants)':'PINC (output-error consts.)','PINC (inverse-PINN constants)':'PINC (inverse-PINN consts.)','PINC (learns its constants)':'PINC (learns its consts.)','ChainNet PINC (indirect constants)':'ChainNet PINC (indirect consts.)','FNN':'FNN','ChainNet FNN':'ChainNet FNN'}
TSH={'attitude doublets':'att.\\ doublets','position steps':'pos.\\ steps','position chirp':'pos.\\ chirp','velocity doublets':'vel.\\ doublets','validation attitude doublet':'val.\\ att.\\ doublet','validation position steps':'val.\\ pos.\\ steps','validation long position chirp':'val.\\ long pos.\\ chirp'}
def ms(s):
    s=s.dropna()
    if len(s)==0: return '--'
    return f'{s.mean():.0f}' if len(s)==1 or s.std()<0.5 else f'{s.mean():.0f} $\\pm$ {s.std():.0f}'
def tab(rows, header, align):
    out='\\begin{tabular}{'+align+'}\\toprule\n'+' & '.join(header)+' \\\\\\midrule\n'
    out+='\n'.join(' & '.join(r)+' \\\\' for r in rows)+'\n\\bottomrule\\end{tabular}'
    return out
T={}
n=t[(t.dof==2)&t.kind.isin(['net','classical'])&t.setup.isin([L,D])].copy()
n['newin']=[(te not in TR[tr]) and not te.startswith('validation') for tr,te in zip(n.train,n.test)]
# T1 cross-input: pitch and x, per train set (single), new types, loop; seed means
for out,col in [('pitch','VAF_pitch'),('x','VAF_x')]:
    rows=[]
    for m in ORDER:
        r=[SHORT[m]]
        allv=[]
        for tr in ['attitude doublets','position steps','position chirp','velocity doublets']:
            d=n[(n.setup==L)&(n.model==m)&(n.train==tr)&n.newin].groupby('seed')[col].mean()
            r.append(ms(d)); allv.append(d.values)
        d=n[(n.setup==L)&(n.model==m)&(n.train!='all mixed')&n.newin].groupby('seed')[col].mean()
        r.append('\\textbf{'+ms(d)+'}'); rows.append(r)
    T[f'cross_{out}']=tab(rows,['Model','att.\\ doublets','pos.\\ steps','pos.\\ chirp','vel.\\ doublets','mean'],'lccccc')
# T direct vs loop (new types mean)
rows=[]
for m in ORDER:
    r=[SHORT[m]]
    for s in [D,L]:
        for col in ['VAF_pitch','VAF_x']:
            r.append(ms(n[(n.setup==s)&(n.model==m)&(n.train!='all mixed')&n.newin].groupby('seed')[col].mean()))
    rows.append(r)
T['direct_loop']=tab(rows,['Model','direct pitch','direct $x$','loop pitch','loop $x$'],'lcccc')
# all mixed per test (loop) pitch and x
for out,col in [('pitch','VAF_pitch'),('x','VAF_x')]:
    rows=[]
    tests=list(TSH)
    for m in ORDER:
        r=[SHORT[m]]+[ms(n[(n.setup==L)&(n.model==m)&(n.train=='all mixed')&(n.test==te)].groupby('seed')[col].mean()) for te in tests]
        rows.append(r)
    T[f'mixed_{out}']=tab(rows,['Model']+[TSH[x] for x in tests],'l'+'c'*7)
# long
rows=[]
V=['validation attitude doublet','validation position steps','validation long position chirp']
for m in ORDER:
    r=[SHORT[m]]
    for col in ['VAF_long_pitch','VAF_long_x']:
        for te in V: r.append(ms(n[(n.setup==L)&(n.model==m)&(n.train=='all mixed')&(n.test==te)].groupby('seed')[col].mean()))
    rows.append(r)
T['long']=tab(rows,['Model']+['pitch: '+TSH[x] for x in V]+['$x$: '+TSH[x] for x in V],'l'+'c'*6)
# horizon
h=['rmse_pitch_deg_0.1s','rmse_pitch_deg_0.5s','rmse_pitch_deg_1.0s','rmse_pitch_deg_2.0s','rmse_pitch_deg_5.0s']; hx=[c.replace('pitch_deg','x_cm') for c in h]
rows=[]
a=n[(n.setup==L)&(n.train=='all mixed')&n.test.str.startswith('validation')]
for m in ORDER:
    d=a[a.model==m]
    rows.append([SHORT[m]]+[f'{d[c].mean():.2f}' for c in h]+[f'{d[c].mean():.1f}' for c in hx])
T['horizon']=tab(rows,['Model']+[f'{s} s' for s in ['0.1','0.5','1','2','5']]*2,'l'+'c'*10)
# sparse
v=t[t.test.astype(str).str.startswith('validation')&(t.setup==L)]
rows=[]
for k in [300,75,20,8]:
    r=[str(k)]
    for col in ['VAF_pitch','VAF_x']:
        for m in ['PINC (indirect constants)','FNN']:
            r.append(ms(v[(v.kind=='sparse')&(v.n_pairs==k)&(v.model==m)].groupby('seed')[col].mean()))
    rows.append(r)
r=['all ($\\approx$ 9{,}000)']
for col in ['VAF_pitch','VAF_x']:
    for m in ['PINC (indirect constants)','FNN']:
        r.append(ms(n[(n.setup==L)&(n.model==m)&(n.train=='all mixed')&n.test.str.startswith('validation')].groupby('seed')[col].mean()))
rows.append(r)
T['sparse']=tab(rows,['examples','pitch PINC','pitch FNN','$x$ PINC','$x$ FNN'],'lcccc')
# noise
rows=[]
for fr in [0.0,0.05,0.20]:
    for m in ['solver (indirect constants)','solver (output-error constants)','PINC (indirect constants)','FNN']:
        if fr==0: d=n[(n.setup==L)&(n.model==m)&(n.train=='all mixed')&n.test.str.startswith('validation')]
        else: d=v[(v.kind=='noise')&(v.noise==fr)&(v.model==m)]
        rows.append([f'{int(fr*100)} \\%',SHORT[m],ms(d.groupby('seed').VAF_pitch.mean()),ms(d.groupby('seed').VAF_x.mean())])
T['noise']=tab(rows,['noise','Model','pitch','$x$'],'llcc')
# constants
def cons(m):
    d=t[(t.dof==2)&(t.train=='all mixed')&(t.model==m)&t.constants.notna()].drop_duplicates('seed')
    P=pd.DataFrame([json.loads(c)['pitch'] for c in d.constants]); C=pd.DataFrame([json.loads(c)['cart'] for c in d.constants])
    return pd.concat([P,C],axis=1)
rows=[]
for m in ['solver (indirect constants)','solver (output-error constants)','solver (inverse-PINN constants)','PINC (learns its constants)']:
    c=cons(m); r=[SHORT[m].replace('Solver ','').replace('(','').replace(')','').replace(' consts.','')]
    for k,f in [('k','{:.1f}'),('cd','{:.2f}'),('mu','{:.0f}'),('b','{:.2f}'),('kbar','{:.2f}'),('cbar','{:.2f}'),('Fc','{:.3f}'),('thb','{:.4f}')]:
        s=c[k]; r.append(f.format(s.mean())+('' if len(s)==1 else ' $\\pm$ '+f.format(s.std())))
    rows.append(r)
T['constants']=tab(rows,['source','$k$','$c_d$','$\\mu$','$b$','$\\bar k$','$\\bar c$','$F_c$','$\\theta_b$'],'lcccccccc')
# controller
c1=json.loads(t[(t.model=='controller')&(t.dof==1)].constants.iloc[0])['att']
c2=json.loads(t[(t.model=='controller')&(t.dof==2)].constants.iloc[0])
code=dict(Kx=1.0,Kv=3.57,Kiv=2.9,Ka=11.0)
rows=[['position gain $K_x$','1.0',f"{c2['pos']['gains']['Kx']:.2f}",'--','--'],
      ['velocity P $K_v$','3.57',f"{c2['pos']['gains']['Kv']:.2f}",'--','--'],
      ['velocity I $K_{iv}$','2.9',f"{c2['pos']['gains']['Kiv']:.2f}",'--','--'],
      ['angle gain $K_a$','11',f"{c2['pos']['gains']['Ka']:.1f}",f"{c2['att']['gains']['Ka']:.1f}",f"{c1['gains']['Ka']:.1f}"],
      ['M explained by the fit (VAF \\%)','--',f"{c2['pos']['fit_VAF']:.0f}",f"{c2['att']['fit_VAF']:.0f}",f"{c1['fit_VAF']:.0f}"]]
T['controller']=tab(rows,['gain','code','2-DOF position mode','2-DOF attitude mode','1-DOF'],'lcccc')
# delay
d=t[t.kind=='delay']
rows=[]
names={(1,'A impulse'):'1-DOF impulses (motors off)',(1,'all mixed'):'1-DOF all mixed',(2,'all mixed'):'2-DOF all mixed'}
VN={'V1 impulse':'val.\\ impulses','V2 steps':'val.\\ steps','V3 long chirp':'val.\\ long chirp','V4 step + chirp':'val.\\ step + chirp','V5 attitude doublet':'val.\\ att.\\ doublet','V6 position steps':'val.\\ pos.\\ steps','V7 long position chirp':'val.\\ long pos.\\ chirp'}
for key,nm in names.items():
    s=d[(d.dof==key[0])&(d.train==key[1])]
    tau=s.groupby('seed').tau_ms.first()
    vv='; '.join(f"{VN[te]} {s[s.test==te].VAF.mean():.0f}" for te in VN if te in set(s.test))
    rows.append([nm,f'{tau.mean():.1f} $\\pm$ {tau.std():.1f}',f'{tau.min():.0f}--{tau.max():.0f}',vv])
T['delay']=tab(rows,['training data','$\\tau$ (ms)','range','validation pitch VAF (direct)'],'lccp{6.5cm}')
# 1-DOF
o=t[(t.dof==1)&t.kind.isin(['net','classical'])]
T1N={'steps':'steps','chirps':'chirps','validation steps':'val.\\ steps','validation long chirp':'val.\\ long chirp','validation step + chirp':'val.\\ step + chirp','impulses (motors off)':'impulses','validation impulses':'val.\\ impulses','doublets: open-loop M injections':'doublet M inj.'}
O1=['solver (indirect constants)','solver (output-error constants)','solver (inverse-PINN constants)','PINC (indirect constants)','PINC (output-error constants)','PINC (inverse-PINN constants)','PINC (learns its constants)','FNN']
for key,tr in [('cl','steps + chirps + doublets'),('ol','open loop only (impulses + doublet M injections)')]:
    rows=[]
    for m in O1:
        d=o[(o.train==tr)&(o.model==m)]
        if d.empty: continue
        r=[SHORT[m]]
        for te in ['steps','chirps','validation steps','validation long chirp','validation step + chirp']:
            r.append(ms(d[(d.setup==L)&(d.test==te)].groupby('seed').VAF_pitch.mean()))
        for te in ['impulses (motors off)','validation impulses','doublets: open-loop M injections','validation long chirp']:
            r.append(ms(d[(d.setup==D)&(d.test==te)].groupby('seed').VAF_pitch.mean()))
        if any(x!='--' for x in r[1:]): rows.append(r)
    T[f'one_{key}']=tab(rows,['Model','steps','chirps','val.\\ steps','val.\\ long chirp','val.\\ step+chirp','impulses','val.\\ impulses','doublet M inj.','val.\\ long chirp'],'l'+'c'*9)
# Bode
b=t[(t.dof==2)&(t.train=='all mixed')&(t.test=='validation long position chirp')&(t.setup==L)]
fq=['0.05','0.1','0.2','0.3','0.5','0.7','1']
rows=[['measured']+[f"{b[f'meas_gain_dB_{f}Hz'].iloc[0]:.1f}" for f in fq]]
for m in ORDER:
    d=b[b.model==m]; rows.append([SHORT[m]]+[f"{d[f'model_gain_dB_{f}Hz'].mean():.1f}" for f in fq])
T['bode']=tab(rows,['Model']+[f'{f} Hz' for f in fq],'l'+'c'*7)
rows=[['measured']+[f"{b[f'meas_phase_deg_{f}Hz'].iloc[0]:.0f}" for f in fq]]
for m in ORDER:
    d=b[b.model==m]; rows.append([SHORT[m]]+[f"{d[f'model_phase_deg_{f}Hz'].mean():.0f}" for f in fq])
T['bode_phase']=tab(rows,['Model']+[f'{f} Hz' for f in fq],'l'+'c'*7)
# residuals
r=t[t.setup.astype(str).str.startswith('one-step')&(t.dof==2)&(t.train=='all mixed')]
rows=[]
for m in ['solver (indirect constants)','solver (output-error constants)']:
    for out in ['pitch','cart']:
        d=r[(r.model==m)&(r.output==out)]
        rows.append([SHORT[m],'pitch' if out=='pitch' else '$x$',f"{d.autocorr_inside_band_pct.mean():.0f}",f"{d.crosscorr_inside_band_pct.mean():.0f}",f"{d.AIC.sum():.0f}"])
T['resid']=tab(rows,['Model','output','autocorr.\\ inside band (\\%)','cross-corr.\\ inside band (\\%)','AIC (sum of 3 val.\\ flights)'],'llccc')
for k,vv in T.items(): open(f'/tmp/rep/T_{k}.tex','w').write(vv)
print(list(T))
