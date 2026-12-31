from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
root=configured_path('PD_WORK_ROOT', 'analysis/')
a=pd.read_csv(root+"activation_results.csv")
c=pd.read_csv(root+"connectivity_results.csv")
for df in (a,c):
    df["on"]=(df["ON/OFF"]=="ON").astype(int)
    df["sit"]=(df["posture"]=="坐位").astype(int)
    df["task"]=(df["task"]=="有任务").astype(int)
terms=["Intercept","on","sit","task","on:sit","on:task","sit:task","on:sit:task"]
# contrast definitions in terms of numeric terms
contrasts={
 "walking_dual_OFF":{"task":1},
 "walking_dual_ON":{"task":1,"on:task":1},
 "sitting_dual_OFF":{"task":1,"sit:task":1},
 "sitting_dual_ON":{"task":1,"sit:task":1,"on:task":1,"on:sit:task":1},
 "dual_task_cost_sit_minus_walk_OFF":{"sit:task":1},
 "dual_task_cost_sit_minus_walk_ON":{"sit:task":1,"on:sit:task":1},
 "ON_minus_OFF_walk_dual":{"on:task":1},
 "ON_minus_OFF_sit_dual":{"on:task":1,"on:sit:task":1},
 "three_way_ON_posture_task":{"on:sit:task":1},
}
def fit(outcome,df,label,method='default'):
    d=df.dropna(subset=[outcome]).copy()
    if method=="default":
        m=smf.mixedlm(f"{outcome} ~ on*sit*task", d, groups=d["subject"]).fit(reml=True)
    else:
        m=smf.mixedlm(f"{outcome} ~ on*sit*task", d, groups=d["subject"]).fit(reml=True,method=method,maxiter=1000)
    fe=list(m.fe_params.index); beta=m.fe_params.values
    cov=m.cov_params().loc[fe,fe].values
    gv=float(m.cov_re.iloc[0,0]) if hasattr(m,"cov_re") else np.nan
    rows=[]
    def add(term,est,se,kind):
        if not np.isfinite(se) or se<=0: z=np.nan; p=np.nan
        else: z=est/se; p=2*norm.sf(abs(z))
        rows.append({"model_id":label,"outcome":outcome,"term":term,"estimate":round(float(est),6),"se":round(float(se),6),"z":round(float(z),3) if np.isfinite(z) else np.nan,"p":round(float(p),6) if np.isfinite(p) else np.nan,"ci_low":round(float(est-1.96*se),6) if np.isfinite(se) else np.nan,"ci_high":round(float(est+1.96*se),6) if np.isfinite(se) else np.nan,"type":kind,"converged":bool(m.converged),"group_var":round(gv,8) if np.isfinite(gv) else np.nan,"n_obs":int(len(d)),"n_groups":int(d["subject"].nunique())})
    for t in terms:
        if t in fe:
            j=fe.index(t); add(t,beta[j],np.sqrt(cov[j,j]),"coefficient")
    for name,w in contrasts.items():
        L=np.zeros(len(fe))
        for k,v in w.items():
            if k in fe: L[fe.index(k)]=v
        est=float(L@beta); se=float(np.sqrt(max(L@cov@L.T,0)))
        add(name,est,se,"contrast")
    return rows,m,d
allrows=[]; model_meta=[]
outcomes=["hbo_global_uM","hbo_anterior_uM","hbo_middle_uM","hbo_posterior_uM","hbr_global_uM","hbo_global_block_uM"]
for out in outcomes:
    rows,m,d=fit(out, a, out)
    allrows+=rows
    model_meta.append({"model_id":out,"outcome":out,"converged":bool(m.converged),"group_var":float(m.cov_re.iloc[0,0]) if hasattr(m,"cov_re") else np.nan,"n_obs":len(d),"n_groups":d["subject"].nunique(),"loglik":float(m.llf)})
    print("FIT",out,"conv",m.converged,"groupvar",m.cov_re.iloc[0,0] if hasattr(m,"cov_re") else "NA",flush=True)
# connectivity models
for pair in ["anterior-middle","anterior-posterior","middle-posterior"]:
    sub=c[c["roi_pair"]==pair]
    rows,m,d=fit("fisher_z",sub,"conn_"+pair,method="powell")
    allrows+=rows
    model_meta.append({"model_id":"conn_"+pair,"outcome":"fisher_z","converged":bool(m.converged),"group_var":float(m.cov_re.iloc[0,0]) if hasattr(m,"cov_re") else np.nan,"n_obs":len(d),"n_groups":d["subject"].nunique(),"loglik":float(m.llf)})
    print("FIT conn",pair,"conv",m.converged,flush=True)
pd.DataFrame(allrows).to_csv(root+"statistics_results.csv",index=False)
pd.DataFrame(model_meta).to_csv(root+"statistics_model_meta.csv",index=False)
# figures
cond_order=[("OFF","行走","无任务"),("OFF","行走","有任务"),("OFF","坐位","无任务"),("OFF","坐位","有任务"),("ON","行走","无任务"),("ON","行走","有任务"),("ON","坐位","无任务"),("ON","坐位","有任务")]
labels=["OFF-walk","OFF-walk+task","OFF-sit","OFF-sit+task","ON-walk","ON-walk+task","ON-sit","ON-sit+task"]
fig,axes=plt.subplots(2,2,figsize=(12,7),sharey=True)
for ax,out in zip(axes.ravel(),outcomes[:4]):
    means=[]; sems=[]
    for tp,po,ta in cond_order:
        x=a[(a["ON/OFF"]==tp)&(a["posture"]==po)&(a["task"]==ta)][out]
        means.append(x.mean()); sems.append(x.std(ddof=1)/np.sqrt(len(x)))
    ax.bar(range(8),means,yerr=sems,capsize=3,color=["#6b7785"]*4+["#d1495b"]*4)
    ax.set_xticks(range(8)); ax.set_xticklabels(labels,rotation=45,ha="right",fontsize=7); ax.set_title(out); ax.axhline(0,color="k",lw=.6)
fig.suptitle("HbO condition means (baseline 0-10 s; task 10-100 s)"); fig.tight_layout(); fig.savefig(root+"figures/hbo_condition_means.png",dpi=160); plt.close(fig)
# connectivity figure
fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
for ax,pair in zip(axes,["anterior-middle","anterior-posterior","middle-posterior"]):
    means=[];sems=[]
    for tp,po,ta in cond_order:
        x=c[(c["ON/OFF"]==tp)&(c["posture"]==po)&(c["task"]==ta)&(c["roi_pair"]==pair)]["fisher_z"]
        means.append(x.mean()); sems.append(x.std(ddof=1)/np.sqrt(len(x)))
    ax.bar(range(8),means,yerr=sems,capsize=3,color=["#6b7785"]*4+["#d1495b"]*4)
    ax.set_xticks(range(8)); ax.set_xticklabels(labels,rotation=45,ha="right",fontsize=6); ax.set_title(pair); ax.axhline(0,color="k",lw=.6)
fig.suptitle("HbO ROI connectivity, Fisher z"); fig.tight_layout(); fig.savefig(root+"figures/connectivity_condition_means.png",dpi=160); plt.close(fig)
print("MODELS",len(model_meta),"ROWS",len(allrows))
print(pd.DataFrame(allrows)[pd.DataFrame(allrows)["term"]=="on:sit:task"][["outcome","estimate","se","p","converged"]].to_string(index=False))
