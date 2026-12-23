import os
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
BLUE,ORANGE,AQUA,VIOLET='#257de0','#f47230','#00b894','#6a4ce2'; GREY='#666666'; SH='#ececec'
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':0.7,'xtick.major.width':0.7,'ytick.major.width':0.7,'lines.linewidth':1.6,'legend.frameon':False,
    'legend.fontsize':7,'axes.labelsize':8,'pdf.fonttype':42})
def lab(ax,s): ax.text(-0.17,1.04,s,transform=ax.transAxes,fontweight='bold',fontsize=10,va='bottom')
W=7.2
# ---------------- Fig A: hierarchy on Newton's memory ----------------
d=json.load(open('newton_hierarchy.json')); K=d['K']; Kc=d['Kc1']; ns=np.array(d['ns']); Km=np.array(d['Km'])
fig,ax=plt.subplots(1,3,figsize=(W,2.35))
a=ax[0]
a.axhline(1,color=GREY,lw=0.8)
a.plot(ns,np.full(len(ns),K),color=AQUA,label=r'$K(n)^{1/n}$ (Petz)')
a.plot(ns,Km**(1/ns),color=ORANGE,label=r'$K_{\rm m}(n)^{1/n}$ (measured)')
a.plot(ns,np.full(len(ns),Kc),color=BLUE,label=r'$K_{\rm c}(n)^{1/n}$ (common)')
a.set_xscale('log'); a.set_xlim(1,4000); a.set_ylim(0.965,1.006); a.set_xlabel('number of memories $n$'); a.set_ylabel('per-memory value')
a.legend(loc='center right',bbox_to_anchor=(1.0,0.42)); lab(a,'a')
a=ax[1]
lin=ns<=4000
a.axhline(0,color=GREY,lw=0.8)
a.plot(ns,ns*np.log2(K),color=AQUA); a.plot(ns,np.log2(Km),color=ORANGE); a.plot(ns,ns*np.log2(Kc),color=BLUE)
nc=1129; a.axvline(nc,color=ORANGE,lw=0.8,ls=':'); a.text(nc+80,5.6,r'$n_{\rm crit}=1129$',color=ORANGE,fontsize=7)
a.set_xlim(0,4000); a.set_ylim(-4,7); a.set_xlabel('number of memories $n$'); a.set_ylabel(r'$\log_2$ of the bound')
a.annotate(r'$K_{\rm c}$: $-0.041$ bits per memory',xy=(70,-2.9),xytext=(1900,-3.2),fontsize=7,color=BLUE,va='center',arrowprops=dict(arrowstyle='-',color=BLUE,lw=0.7))
a.text(3950,6.2,'Petz',color=AQUA,fontsize=7,ha='right'); a.text(3950,3.4,'measured',color=ORANGE,fontsize=7,ha='right')
lab(a,'b')
r=json.load(open('relay.json')); A=np.array(r['A']); U=np.array(r['U']); KK=np.array(r['K'])
nr=json.load(open('newton_r.json')); x=np.array(nr['rs']); a=ax[2]
a.axhline(1,color=GREY,lw=0.8)
a.plot(x,nr['Kp'],color=AQUA,label='Petz $K$'); a.plot(x,nr['Km'],color=ORANGE,label=r'measured $K_{\rm m}(1)$')
a.plot(x,np.minimum(nr['U'],nr['Kp']),color=BLUE,label=r'certified bound on $K_{\rm c}$')
a.axvline(63/65,color=GREY,lw=0.8,ls=':'); a.text(63/65-0.004,0.905,'$r=63/65$',fontsize=7,color=GREY,ha='right')
a.set_xlim(0.8,1); a.set_ylim(0.9,1.01); a.set_xlabel('GHZ coherence $r$'); a.set_ylabel('one memory'); a.legend(loc='lower left',bbox_to_anchor=(0.0,0.12)); lab(a,'c')
fig.tight_layout(w_pad=2.2); fig.savefig('figA_hierarchy.pdf'); fig.savefig('figA_hierarchy.png',dpi=200); plt.close(fig)
# ---------------- Fig B: relay of two certificates ----------------
fig,ax=plt.subplots(1,3,figsize=(W,2.35))
rs=np.array(r['rs']); a=ax[0]
a.axvspan(0,0.8,color='#eaf2fc',lw=0); a.axvspan(0.8,1,color='#fdeee6',lw=0)
a.plot(rs,np.array(r['maxK'])-1,color=AQUA,label='Petz value')
a.plot(rs,np.array(r['maxU'])-1,color=VIOLET,label='relaxed certificate $U$')
a.plot(rs,np.array(r['maxB'])-1,color=BLUE,lw=2.2,label=r'$\min(U,\,$Petz$)$')
a.set_yscale('symlog',linthresh=1e-3,linscale=0.6); a.set_ylim(-2e-4,1)
a.text(0.4,2.5e-3,'Ineq. 1 (Petz)',ha='center',fontsize=7,color=GREY); a.text(0.9,0.12,'Ineq. 2\n($U$)',ha='center',fontsize=7,color=GREY)
a.axvline(0.690,color=VIOLET,lw=0.7,ls=':'); a.axvline(0.917,color=AQUA,lw=0.7,ls=':')
a.set_xlim(0,1); a.set_xlabel('probe parameter $r$'); a.set_ylabel(r'max over channels and axes $-$ 1'); a.legend(loc='center left',bbox_to_anchor=(0.0,0.55),fontsize=6.5); lab(a,'a')
a=ax[1]
cat=np.where((U<=1)&(KK<=1),0,np.where(U<=1,1,np.where(KK<=1,2,3)))
cmap=ListedColormap(['#d6e6fa',VIOLET,AQUA,'#ec4647'])
a.pcolormesh(rs,A,cat,cmap=cmap,vmin=-0.5,vmax=3.5,shading='nearest',rasterized=True)
a.axvline(0.8,color='k',lw=0.8,ls='--')
a.set_xlabel('probe parameter $r$'); a.set_ylabel(r'$\lambda_X=\lambda_Y$ on the sphere')
from matplotlib.patches import Patch
a.legend(handles=[Patch(color='#d6e6fa',label='both $\\leq1$'),Patch(color=VIOLET,label='only $U\\leq1$'),Patch(color=AQUA,label='only Petz $\\leq1$')],
         loc='lower left',fontsize=6.5,frameon=True,facecolor='white',edgecolor='none',framealpha=0.9); lab(a,'b')
print("neither region present:",(cat==3).any())
s=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'supplement', 'common_scans', 'scan_repcodes_dist.json'))); a=ax[2]; bins=np.linspace(0,0.25,51)
for c,m in zip([BLUE,ORANGE,AQUA,VIOLET],('3','5','7','9')):
    g=np.maximum(np.array(s[m]['g']),0); a.hist(g,bins=bins,histtype='step',color=c,lw=1.4,label=f'$m={m}$'+(' (theorem)' if m=='3' else ''))
a.set_xlabel(r'margin $\min_r\,(1-B)/(1-r^2)$'); a.set_ylabel('channels $\\times$ axes'); a.legend(loc='upper right'); lab(a,'c')
fig.tight_layout(w_pad=2.2); fig.savefig('figB_relay.pdf'); fig.savefig('figB_relay.png',dpi=200); plt.close(fig)
# ---------------- Fig C: collective gain ----------------
g=json.load(open('gain.json')); fig,ax=plt.subplots(1,2,figsize=(W*0.68,2.35))
a=ax[0]; q=g['lam'][0]**2+g['lam'][1]**2
R=np.linspace(0,0.999,300); L=np.linspace(0,np.sqrt(1-q),300); M=np.zeros((300,300))
for i,rr in enumerate(R):
    t0=(rr+L)/(1+rr*L); t1=(L-rr)/(1-rr*L); D=1-rr*rr*L*L; cp2=(1-rr*rr)*q/D; h=1+t0*t1
    Cm=np.sqrt((1+t0*t0)*(1+t1*t1))-(abs(h)+2*cp2); Cd=((t0-t1)/2)**2-cp2
    M[:,i]=np.where(Cm>=0,0,np.where(Cd>=0,1,2))
a.pcolormesh(R,L,M,cmap=ListedColormap(['#d6e6fa','#fbd3bd',ORANGE]),vmin=-0.5,vmax=2.5,shading='nearest',rasterized=True)
a.plot([g['r']],[g['lam'][2]],'*',color='k',ms=8)
a.set_xlabel('probe parameter $r$'); a.set_ylabel(r'$\lambda_\parallel$ (Schmidt axis)')
a.legend(handles=[Patch(color='#d6e6fa',label='(C): $K_{\\rm c}$ multiplicative'),Patch(color='#fbd3bd',label='(C) fails, eigenbasis optimal'),Patch(color=ORANGE,label='$\\sigma_x$ basis optimal'),
    plt.Line2D([],[],marker='*',color='k',ls='',label='certified instance')],loc='upper right',fontsize=6,frameon=True,facecolor='white',edgecolor='none',framealpha=0.92); lab(a,'a')
a=ax[1]; nn=np.arange(1,5); env=(g['u']/(g['V1']/g['tw']))**nn-1
a.plot(nn,env,color=VIOLET,marker='',label=r'certificate $(u/K_{\rm c}(1))^n$')
a.plot([1,2,3],[1e-9]*3,'o',color=BLUE,ms=5,mfc='white',label='numerical optimum: no gain')
a.plot([4],[g['ratio4_cert']-1],'o',color=BLUE,ms=5,label='Arb-certified lower bound')
a.set_yscale('symlog',linthresh=1e-6); a.set_ylim(-1e-7,1); a.set_xticks(nn)
a.set_xlabel('number of memories $n$'); a.set_ylabel(r'$K_{\rm c}(n)/K_{\rm c}(1)^n-1$'); a.legend(loc='center left',bbox_to_anchor=(0.0,0.5),fontsize=6.5); lab(a,'b')
fig.tight_layout(w_pad=2.2); fig.savefig('figC_gain.pdf'); fig.savefig('figC_gain.png',dpi=200); plt.close(fig)
