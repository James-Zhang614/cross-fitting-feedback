"""Draws Figures 2-5 of the paper from the CSV files in data/ (a subset of the columns in results/ of the replication package).
usage: python figures/make_figures.py        writes fig/*.pdf"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
from math import erf, sqrt
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W=6.4; Z=1.959963984540054
RED,AMBER,BLUE,LIGHT,GREEN,GREY,INK='#C2410C','#D97845','#1D5FA5','#5B8FC4','#0B7A5B','#767676','#222222'
def style():
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titlelocation':'left','legend.frameon':False,'axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42,'savefig.bbox':'tight','savefig.pad_inches':.02,'mathtext.fontset':'dejavusans'})
def data(f): return pd.read_csv(os.path.join(HERE,'data',f+'.csv'))
def size(rho): return 100*(1-np.vectorize(erf)(Z/np.sqrt(1+np.asarray(rho,float))/sqrt(2)))
def save(fig,name): p=os.path.join(HERE,'fig',name+'.pdf'); os.makedirs(os.path.dirname(p),exist_ok=True); fig.savefig(p); return fig,p
def letter(ax,s,dx=-.12): ax.text(dx,1.03,s,transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')

def growth():
    """Figure 2: rejection rates when the number of cells grows with the sample"""
    d=data('growth'); fig,axs=plt.subplots(1,2,figsize=(W-.12,2.75),sharey=True,layout='constrained')
    L=[('Conventional','rej','se',RED,'o','-',RED,'Conventional, HC3'),('Ring','rej','se',AMBER,'s','--',AMBER,'Ring, HC3'),('Conventional','rejc','sec',RED,'o',':','white','Conventional, corrected SE'),('One-way','rej','se',BLUE,'^','-',BLUE,'One-way, HC3'),('Tilted','rej','se',GREEN,'D','-.',GREEN,'Conventional with tilted labels, HC3')]
    for ax,law,t in zip(axs,('chi2','signs'),(r'Skewed errors ($\chi^2_3$)','Same errors with random signs')):
        ax.axhline(5,color=GREY,lw=.8,zorder=0)
        for i,(g,y,s,c,m,ls,mf,lab) in enumerate(L):
            q=d[(d.law==law)&(d.design==g)].sort_values('n'); ax.errorbar(q.n*(1.05**(i-2)),q[y],1.96*q[s],color=c,marker=m,ms=4.2,mfc=mf,mew=1,lw=1.2,ls=ls,elinewidth=.8,capsize=0,label=lab)
        ax.set_xscale('log'); n=[200,400,800,1600,3200,6400,12800]; ax.xaxis.set_major_locator(FixedLocator(n)); ax.xaxis.set_major_formatter(FixedFormatter(['200','400','800','1.6k','3.2k','6.4k','12.8k'])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlabel('Sample size'); ax.set_title(t)
    axs[0].set_ylabel('Rejection rate of a 5% test (%)'); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=3,columnspacing=1.4,handlelength=2.6); letter(axs[0],'a',-.13); letter(axs[1],'b',-.05); return save(fig,'growth')
LAWS=[('normal','Normal','o'),('chi2_10',r'$\chi^2_{10}$','v'),('chi2_3',r'$\chi^2_3$','s'),('ln0.5','Log-normal (0.5)','D'),('chi2_1',r'$\chi^2_1$','^'),('ln1.0','Log-normal (1)','P')]
def ledger():
    """Figure 3: hidden share against its formula, rejection rate against the hidden share, and the variance with squared and with tilted labels"""
    d=data('ledger'); fig,axs=plt.subplots(1,3,figsize=(W-.12,2.85),layout='constrained'); axs[0].plot([0,.27],[0,.27],color=GREY,lw=.9,zorder=0); r=np.linspace(0,.27,50); axs[1].plot(r,size(r),color=GREY,lw=.9,zorder=0); H=[]
    for law,lab,mk in LAWS:
        s,t=[d[(d.law==law)&(d.design==q)].sort_values('cells') for q in('conv_S','conv_T')]; k=dict(ms=4.2,mew=.9,ls='none')
        axs[0].plot(s.pshare,s.share,mk,color=RED,mfc='none',**k); axs[1].plot(s.share,s.rej,mk,color=RED,mfc='none',**k); axs[1].plot(t.share,t.rej,mk,color=GREEN,mfc=GREEN,**k); H.append(plt.Line2D([],[],marker=mk,color=INK,mfc='none',label=lab,**k))
        if law in('chi2_3','chi2_1','ln1.0'):
            axs[2].plot(s.cells,100*(s['var']-1),mk+'-',color=RED,mfc='white',ms=4.2,mew=.9,lw=1.1); axs[2].plot(t.cells,100*(t['var']-1),mk+'--',color=GREEN,mfc=GREEN,ms=4.2,mew=.9,lw=1.1)
    H+=[plt.Line2D([],[],color=RED,marker='o',mfc='white',ms=4.2,lw=1.1,label='Squared residuals'),plt.Line2D([],[],color=GREEN,marker='o',ms=4.2,lw=1.1,ls='--',label='Tilted labels')]
    axs[0].set(xlabel='Predicted hidden share',ylabel='Simulated hidden share',xlim=(-.015,.32),ylim=(-.015,.28)); axs[1].set(xlabel='Simulated hidden share',ylabel='Rejection rate (%)',xlim=(-.015,.27)); axs[2].set(xlabel='Number of cells',ylabel='Extra variance (%)')
    axs[2].set_xscale('log',base=2); axs[2].xaxis.set_major_locator(FixedLocator([5,10,20,40,80])); axs[2].xaxis.set_major_formatter(FixedFormatter(['5','10','20','40','80'])); axs[2].margins(.06)
    fig.legend(handles=H,loc='outside lower center',ncols=4,columnspacing=1.3,handletextpad=.5)
    for a,l in zip(axs,'abc'): letter(a,l,-.24)
    return save(fig,'ledger')
LEARN=dict(tree='Shallow tree',rf='Random forest',xgb='XGBoost',nn='Neural network',sb='Sandwich boosting',krr='Kernel ridge',lasso='Lasso',enet='Elastic net')
SETS=[('401k','Assets'),('smoking','Smoking'),('wage1976','Wages'),('women1975',"Women's wages"),('earnings','Earnings'),('wage1976m',"Men's wages"),('housing','Housing'),('gifts','Gifts')]
def real():
    """Figure 5: real regressions. Top: standard error relative to least squares; bottom: estimated hidden share of the variance, by learner"""
    d=data('real'); L=['rf','xgb','nn','sb','lasso']; fig,axs=plt.subplots(2,5,figsize=(W-.12,4.7),sharex='row',sharey=True,layout='constrained'); y=np.arange(len(SETS))
    M=[('conv',RED,'o','white','Conventional, natural label',-.22),('oneway',BLUE,'^',BLUE,'One-way, natural label',0.),('dec',GREEN,'D',GREEN,'Conventional, decorrelated label',.22)]
    for j,l in enumerate(L):
        g=d[d.learner==l].set_index('data').loc[[k for k,_ in SETS]]; a,b=axs[0,j],axs[1,j]; a.axvline(1,color=GREY,lw=.8,zorder=0); b.axvline(0,color=GREY,lw=.8,zorder=0); a.set_title(LEARN[l].replace(' ','\n'))
        for q,c,m,mf,lab,o in M: a.plot(g[q],y+o,m,color=c,mfc=mf,ms=4,mew=.9,label=lab)
        for (q,c,m,mf,_,o) in (M[0],M[2]): e='share' if q=='conv' else 'share_dec'; b.errorbar(g[e],y+o,xerr=1.96*g[e+'_se'],fmt=m,color=c,mfc=mf,ms=4,mew=.9,elinewidth=.8)
        for x in (a,b):
            x.tick_params(axis='y',length=0)
            for k in range(1,len(SETS)): x.axhline(k-.5,color='#E4E4E4',lw=.6,zorder=0)
    axs[0,0].set_yticks(y,[n for _,n in SETS]); axs[0,0].set_ylim(len(SETS)-.5,-.5); axs[0,0].set_xlim(.25,1.62); axs[1,0].set_xlim(-34,44); axs[0,0].xaxis.set_major_locator(FixedLocator([.5,1,1.5])); axs[1,0].xaxis.set_major_locator(FixedLocator([-20,0,20,40]))
    for x in axs[0]: x.tick_params(labelbottom=True)
    axs[0,2].set_xlabel('Standard error relative to least squares'); axs[1,2].set_xlabel('Estimated hidden share of the variance (%)'); h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='outside lower center',ncols=3,columnspacing=1.6,handletextpad=.4)
    letter(axs[0,0],'a',-.62); letter(axs[1,0],'b',-.62); return save(fig,'real')
def complexity():
    """Figure 4: hidden share against the instability of the learned weights, and variance of the slope along two complexity paths"""
    d=data('complexity'); L=data('ledger'); L=L[(L.law=='chi2_3')&(L.design=='conv_S')].sort_values('cells'); fig,(a,b,c)=plt.subplots(1,3,figsize=(W-.12,3.35),width_ratios=[1.35,1,1],layout='constrained')
    x=np.linspace(0,.47,60); a.plot(x,100*x*(8/3)/6/(1+x),color=GREY,lw=.9,zorder=0); a.plot(6*L.cells/1280,100*L.share,'s',color=INK,mfc='white',ms=4.4,mew=1,label='Fixed bins')
    for l,m,o,mf in (('rf','o',0,RED),('xgb','^',0,'white'),('nn','D',.02,RED),('sb','v',0,'white'),('tree','P',.006,RED)):
        g=d[(d.learner==l)&(d.design=='conv_S')&(d.setting=='onefeature')&(d.sharese<1.5)]; a.errorbar(g.nu,g.share,1.96*g.sharese,color=BLUE,marker=m,mfc=BLUE if mf==RED else 'white',ms=5.2,mew=1.1,lw=0,elinewidth=.8,capsize=0,zorder=4)
        g=d[(d.learner==l)&(d.design=='conv_S')&(d.setting!='onefeature')].sort_values('nu'); a.errorbar(g.nu+o,g.share,1.96*g.sharese,color=RED,marker=m,mfc=mf,ms=4.6,mew=1,lw=1 if len(g)>1 else 0,elinewidth=.6,capsize=0,zorder=5 if l=='nn' else 2,label=LEARN[l])
    a.set(xlabel='Instability of the log weights',ylabel='Hidden share (%)',ylim=(0,14.5),xlim=(0,.48)); a.text(.20,9.3,'formula',color='#6B6B6B',fontsize=8,ha='right'); a.text(.322,8.9,'one feature',color=BLUE,fontsize=8,va='center'); a.text(.205,.75,'five features',color=RED,fontsize=8,va='center')
    M=[('conv_S',RED,'o','-','white','Conventional, squared residuals'),('conv_T',GREEN,'D','-.',GREEN,'Conventional, tilted labels'),('oneway_S',BLUE,'^','--',BLUE,'One-way, squared residuals')]
    for q,l,p,v,t in ((b,'rf','leaf',[40,20,10,5,2],'Minimum leaf size'),(c,'xgb','rounds',[15,60,120,240],'Boosting rounds')):
        k=np.arange(len(v)); q.set_title(LEARN[l])
        for i,(e,col,m,ls,mf,lab) in enumerate(M): g=d[(d.learner==l)&(d.design==e)].set_index('setting').loc[['%s%d'%(p,u) for u in v]]; q.errorbar(k+.07*(i-1),g['var'],1.96*g.varse,color=col,marker=m,ls=ls,mfc=mf,ms=4.2,mew=1,lw=1.2,elinewidth=.8,capsize=0,label=lab)
        q.set_xticks(k,[str(u) for u in v]); q.set_xlabel(t); q.set_ylim(.38,.83)
    b.set_ylabel('Variance relative to least squares'); c.tick_params(labelleft=False); a.legend(loc='upper center',bbox_to_anchor=(.45,-.24),ncols=2,columnspacing=1.2,handletextpad=.5,borderpad=0,handlelength=1.5); fig.legend(*b.get_legend_handles_labels(),loc='lower right',bbox_to_anchor=(.985,.005),borderpad=0,handlelength=2.6)
    letter(a,'a',-.2); letter(b,'b',-.3); letter(c,'c',-.13); return save(fig,'complexity')
if __name__=='__main__':
    style()
    for f in (growth,ledger,complexity,real): f()
