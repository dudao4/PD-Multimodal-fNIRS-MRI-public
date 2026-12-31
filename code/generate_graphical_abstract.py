"""Generate a standalone graphical abstract from the archived illustration assets and tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

@matplotlib.rc_context(rc=matplotlib.rcParamsDefault)
def render_graphical_abstract(package):
    package=Path(package); tables=package/'tables'; figures=package/'figures'
    master=pd.read_csv(tables/'master_subject_v3.csv'); clinical=pd.read_csv(tables/'updrs_complete_37_paired.csv')
    turn=pd.read_csv(tables/'stats_turn_glm_47ch.csv'); mantel=pd.read_csv(tables/'mantel_permutation_bold_fnirs.csv')
    dti=pd.read_csv(tables/'stats_dti_sitting_key_ci_v2.csv'); t=dti.iloc[0]
    sig=turn[(turn.pipeline=='tddr_glm')&(turn.contrast=='ALL_mean')].q_47ch.lt(.05).sum()
    fig=plt.figure(figsize=(14,7.5),dpi=300,facecolor='white'); ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    def card(x,y,w,h,fill,edge): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=0.015',fc=fill,ec=edge,lw=1.3))
    def label(x,y,s,fs=12,color='#172B40',weight='normal'): ax.text(x,y,s,ha='center',va='center',fontsize=fs,color=color,fontweight=weight,linespacing=1.3)
    label(.5,.955,'Levodopa challenge in Parkinson’s disease',21,weight='bold')
    label(.5,.895,'37 patients  |  296 fNIRS recordings  |  Synchronized walking and turning  |  Multimodal MRI',11)
    card(.04,.39,.42,.44,'#FFF6F4','#D55B4F');card(.54,.39,.42,.44,'#F0FAF8','#15887B')
    label(.25,.795,'MEDICATION OFF',15,'#B92E31','bold');label(.75,.795,'MEDICATION ON',15,'#14766C','bold')
    for x,name in [(.105,'asset_brain_off.jpg'),(.605,'asset_brain_on.jpg')]:
        picture=fig.add_axes([x,.49,.29,.27]);picture.imshow(Image.open(figures/'assets'/name));picture.axis('off')
    label(.25,.46,'Compensatory cortical load',12,'#B92E31','bold');label(.75,.46,'Task-dependent cortical responses',12,'#14766C','bold')
    ax.add_patch(FancyArrowPatch((.465,.615),(.535,.615),arrowstyle='-|>',mutation_scale=22,lw=2.3,color='#DA972C'))
    label(.5,.67,'Levodopa',9,'#97620A','bold')
    card(.04,.235,.28,.105,'#F5F8FC','#A7B8C9');card(.36,.235,.28,.105,'#F5F8FC','#A7B8C9');card(.68,.235,.28,.105,'#F5F8FC','#A7B8C9')
    label(.18,.31,'Motor score improvement',10,weight='bold');label(.18,.265,f'{clinical.updrs_imp_pct.mean():.1f}%',17,'#14766C','bold')
    label(.5,.31,'180° turning duration',10,weight='bold');label(.5,.265,f'{master.median_turn_dur_s_ON_minus_OFF_pct.mean():.1f}%',17,'#14766C','bold')
    label(.82,.31,'Prolonged turns >5 s',10,weight='bold');label(.82,.265,f'{master.prolonged_turn_gt5s_pct_OFF.mean():.1f}% → {master.prolonged_turn_gt5s_pct_ON.mean():.1f}%',17,'#14766C','bold')
    card(.04,.045,.92,.145,'#F8FAFC','#C1CBD4')
    label(.19,.153,'Turning GLM',11,weight='bold');label(.19,.095,f'{sig}/47 FDR-significant channels\nTDDR-GLM',10)
    label(.5,.153,'Group network concordance',11,weight='bold');label(.5,.095,f'7-ROI ρ = {mantel.iloc[0].spearman_rho:.3f}\n47-channel r = {mantel.iloc[1].pearson_r:.3f}',10)
    label(.81,.153,'Cortico-striatal FA',11,weight='bold');label(.81,.095,f'ON motor activation\nρ = {t.spearman_rho:.3f}',10)
    fig.savefig(figures/'Graphical_Abstract_300dpi.png',dpi=300,facecolor='white');plt.close(fig)

if __name__=='__main__':render_graphical_abstract(Path(__file__).resolve().parent.parent)
