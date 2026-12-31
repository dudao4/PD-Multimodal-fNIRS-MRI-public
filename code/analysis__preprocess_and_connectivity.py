from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, csv, json, math, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from mne.preprocessing.nirs._tddr import _TDDR
warnings.filterwarnings("ignore")
root=Path(configured_path('PD_WORK_ROOT', 'analysis'))
root.mkdir(parents=True,exist_ok=True)
(root/"figures").mkdir(exist_ok=True)
data_root=Path(configured_path('PD_FNIRS_ROOT', ''))
events=pd.read_csv(root/"events_conditions.csv")
# channel geometry and ROI bands from the 47-channel montage
topo=pd.read_csv(data_root/"分析数据"/"全头通道拓扑_主montage.csv")
topo["x_mid"]=(topo["光源x"]+topo["探测器x"])/2
topo["y_mid"]=(topo["光源y"]+topo["探测器y"])/2
def roi_for(y):
    if y>=26: return "anterior"
    if y>=18: return "middle"
    return "posterior"
topo["roi"]=topo["y_mid"].map(roi_for)
topo[["通道","x_mid","y_mid","源探距离","roi"]].to_csv(root/"roi_channels.csv",index=False)
roi_names=["anterior","middle","posterior"]; roi_mask={k:(topo["roi"]==k).to_numpy() for k in roi_names}
n_ch=len(topo)
# absorption matrix from MNE 1.9 data at 730/850 (includes 0.2303); distance meters; DPF
abs_coef=np.array([[89.817,253.83666],[243.6574,159.210996]],float)
dist_m=0.03; dpf=6.0
iEL=np.linalg.pinv(abs_coef*dist_m*dpf)
# filter design
def sos_band(fs, lo, hi, order=3):
    return butter(order, [lo/(fs/2), hi/(fs/2)], btype="bandpass", output="sos")
# output accumulators
qc_rows=[]; summary_rows=[]; act_rows=[]; conn_rows=[]; channel_rows=[]
# helpers
def finite_corr(a,b):
    if a.size<5 or np.std(a)==0 or np.std(b)==0: return np.nan
    c=np.corrcoef(a,b)[0,1]
    return float(c) if np.isfinite(c) else np.nan
def zcorr(r):
    if not np.isfinite(r): return np.nan
    # Fisher z
    if r>=1: r=0.999999
    if r<=-1: r=-0.999999
    return float(np.arctanh(r))
for i,row in events.iterrows():
    path=Path(row["full_path"])
    try:
        m=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=["RawData","time","stimulus","ProbeArray","pInfo"])
        t=np.asarray(m["time"],float).ravel(); t=t-t[0]
        I=np.stack([np.asarray(m["RawData"].waveLenA,float),np.asarray(m["RawData"].waveLenB,float)],axis=-1) # time, ch, 2
        if I.shape[0]!=len(t) or I.shape[1]!=n_ch:
            raise ValueError(f"shape mismatch I={I.shape} time={len(t)}")
        fs=float(np.median(np.diff(t))**-1) if len(t)>1 else 11.0
        # raw intensity validity
        invalid=np.mean((I<=0)|(~np.isfinite(I)),axis=0) # time, wavelength -> times/wavelength
        invalid_frac=np.mean(invalid,axis=1)
        I2=np.abs(I.copy()); I2[I2==0]=np.finfo(float).eps
        # per channel/wavelength mean normalisation, natural log, as MNE optical_density
        od=-np.log(I2/np.mean(I2,axis=0,keepdims=True)) # time,ch,2
        # SCI on 0.7-1.5 Hz OD
        sos_sci=sos_band(fs,0.7,1.5,4)
        f730=sosfiltfilt(sos_sci,od[:,:,0],axis=0)
        f850=sosfiltfilt(sos_sci,od[:,:,1],axis=0)
        sci=np.array([finite_corr(f730[:,j],f850[:,j]) for j in range(n_ch)],float)
        sci=np.where(np.isfinite(sci),sci,0.0)
        # motion ratio: fraction of large first differences, per wavelength; max of two
        mr=[]
        for w in range(2):
            d=np.diff(od[:,:,w],axis=0)
            med=np.median(d,axis=0); mad=np.median(np.abs(d-med),axis=0)
            thr=med+5*1.4826*mad
            mr.append(np.mean(np.abs(d)>thr,axis=0))
        motion_ratio=np.max(np.vstack(mr),axis=0)
        bad_sci=sci<0.2; bad_motion=motion_ratio>0.20; bad_invalid=invalid_frac>0.05
        bad=bad_sci|bad_motion|bad_invalid
        good=~bad
        reasons=[]
        for j in range(n_ch):
            rr=[]
            if bad_sci[j]: rr.append("SCI<0.2")
            if bad_motion[j]: rr.append("motion_ratio>0.2")
            if bad_invalid[j]: rr.append("invalid_intensity")
            reasons.append(";".join(rr) if rr else "good")
            qc_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"channel":int(topo["通道"].iloc[j]),"roi":topo["roi"].iloc[j],"sci":round(float(sci[j]),4),"motion_ratio":round(float(motion_ratio[j]),4),"bad_channel":bool(bad[j]),"bad_reason":reasons[j],"invalid_fraction":round(float(invalid_frac[j]),4)})
        # TDDR per wavelength
        odc=od.copy()
        for w in range(2):
            odc[:,:,w]=_TDDR(od[:,:,w],fs)
        # MBLL
        h=np.einsum("ij,tcj->tci",iEL,odc)*1.0e-3*1.0e6 # micromolar
        # bandpass HbO/HbR
        sos=sos_band(fs,0.01,0.1,3)
        hbp=np.empty_like(h)
        for w in range(2):
            hbp[:,:,w]=sosfiltfilt(sos,h[:,:,w],axis=0)
        hbo=hbp[:,:,0]; hbr=hbp[:,:,1]
        base=(t<10); task=(t>=10)&(t<100); block=(t>=10)
        if task.sum()<50: raise ValueError("task window too short")
        hbo_base=np.mean(hbo[base],axis=0) if base.any() else np.zeros(n_ch)
        hbr_base=np.mean(hbr[base],axis=0) if base.any() else np.zeros(n_ch)
        hbo_task=np.mean(hbo[task],axis=0)-hbo_base
        hbr_task=np.mean(hbr[task],axis=0)-hbr_base
        hbo_block=np.mean(hbo[block],axis=0)-hbo_base
        hbr_block=np.mean(hbr[block],axis=0)-hbr_base
        def roi_mean(x,mask_good_part):
            out={}
            for k in roi_names:
                mk=roi_mask[k]&mask_good_part
                out[k]=float(np.mean(x[mk])) if mk.any() else np.nan
            return out
        # global and ROI activation
        good_mask=good
        hbo_roi=roi_mean(hbo_task,good_mask); hbr_roi=roi_mean(hbr_task,good_mask)
        hbo_roi_block=roi_mean(hbo_block,good_mask); hbr_roi_block=roi_mean(hbr_block,good_mask)
        glob=float(np.mean(hbo_task[good_mask])) if good_mask.any() else np.nan
        globr=float(np.mean(hbr_task[good_mask])) if good_mask.any() else np.nan
        glob_block=float(np.mean(hbo_block[good_mask])) if good_mask.any() else np.nan
        act_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"n_good_channels":int(good_mask.sum()),"n_bad_channels":int((~good_mask).sum()),"hbo_global_uM":round(glob,6) if np.isfinite(glob) else np.nan,"hbr_global_uM":round(globr,6) if np.isfinite(globr) else np.nan,"hbo_global_block_uM":round(glob_block,6) if np.isfinite(glob_block) else np.nan,"hbo_anterior_uM":round(hbo_roi["anterior"],6),"hbo_middle_uM":round(hbo_roi["middle"],6),"hbo_posterior_uM":round(hbo_roi["posterior"],6),"hbr_anterior_uM":round(hbr_roi["anterior"],6),"hbr_middle_uM":round(hbr_roi["middle"],6),"hbr_posterior_uM":round(hbr_roi["posterior"],6),"hbo_anterior_block_uM":round(hbo_roi_block["anterior"],6),"hbo_middle_block_uM":round(hbo_roi_block["middle"],6),"hbo_posterior_block_uM":round(hbo_roi_block["posterior"],6)})
        # channel-level activation
        for j in range(n_ch):
            channel_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"channel":int(topo["通道"].iloc[j]),"roi":topo["roi"].iloc[j],"hbo_task_uM":round(float(hbo_task[j]),6),"hbr_task_uM":round(float(hbr_task[j]),6),"hbo_block_uM":round(float(hbo_block[j]),6),"good_channel":bool(good_mask[j])})
        # connectivity: ROI mean timeseries (baseline-corrected, task window), per condition
        roi_ts={}
        for k in roi_names:
            mk=roi_mask[k]&good_mask
            if mk.any():
                ts=np.mean(hbo[:,mk],axis=1)
                ts=ts-np.mean(ts[base]) if base.any() else ts
                roi_ts[k]=ts[task]
            else: roi_ts[k]=np.array([])
        for a,b in [("anterior","middle"),("anterior","posterior"),("middle","posterior")]:
            r=finite_corr(roi_ts[a],roi_ts[b]) if roi_ts[a].size and roi_ts[b].size else np.nan
            conn_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"roi_pair":a+"-"+b,"pearson_r":round(r,5) if np.isfinite(r) else np.nan,"fisher_z":round(zcorr(r),5) if np.isfinite(r) else np.nan,"n_samples":int(task.sum()),"method":"ROI mean cleaned HbO, 10-100s"})
        # per-condition qc summary
        summary_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"duration_s":round(float(row["duration_s"]),1),"fs_hz":round(fs,3),"n_channels":n_ch,"n_good":int(good_mask.sum()),"n_bad":int((~good_mask).sum()),"n_bad_sci":int(bad_sci.sum()),"n_bad_motion":int(bad_motion.sum()),"mean_sci":round(float(np.nanmean(sci)),4),"median_sci":round(float(np.nanmedian(sci)),4),"median_motion_ratio":round(float(np.nanmedian(motion_ratio)),4),"max_motion_ratio":round(float(np.nanmax(motion_ratio)),4),"baseline_frames":int(base.sum()),"task_frames":int(task.sum())})
    except Exception as e:
        print("ERROR",row["subject"],row["condition"],path,e,flush=True)
        # still add a row? record failure
        summary_rows.append({"subject":row["subject"],"ON/OFF":row["ON/OFF"],"posture":row["posture"],"task":row["task"],"condition":row["condition"],"duration_s":row["duration_s"],"fs_hz":row["fs_hz"],"n_channels":n_ch,"n_good":0,"n_bad":n_ch,"n_bad_sci":0,"n_bad_motion":0,"mean_sci":np.nan,"median_sci":np.nan,"median_motion_ratio":np.nan,"max_motion_ratio":np.nan,"baseline_frames":0,"task_frames":0})
    if (i+1)%50==0: print("DONE",i+1,"/",len(events),flush=True)
# write
pd.DataFrame(qc_rows).to_csv(root/"qc_report.csv",index=False)
pd.DataFrame(summary_rows).to_csv(root/"preprocessing_qc_summary.csv",index=False)
pd.DataFrame(act_rows).to_csv(root/"activation_results.csv",index=False)
pd.DataFrame(channel_rows).to_csv(root/"channel_activation_results.csv",index=False)
pd.DataFrame(conn_rows).to_csv(root/"connectivity_results.csv",index=False)
print("TOTAL",len(events),"QC_ROWS",len(qc_rows),"ACT",len(act_rows),"CHANNEL",len(channel_rows),"CONN",len(conn_rows))
