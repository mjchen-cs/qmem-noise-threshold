import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C=['#257de0','#f47230','#00b894','#6a4ce2']; G='#666666'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.grid':True,'grid.color':'#eee','lines.linewidth':2})
fig,ax=plt.subplots(2,2,figsize=(9,7))
# (a) repetition codes
d=json.load(open('scan_repcodes_dist.json')); bins=np.linspace(0,0.5,51)
for c,m in zip(C,('3','5','7','9')):
    g=np.maximum(np.array(d[m]['g']),0); ax[0,0].hist(g,bins=bins,histtype='step',color=c,lw=2,label=f'm = {m}')
ax[0,0].set_xlabel(r'$\min_r\,(1-B)/(1-r^2)$'); ax[0,0].set_ylabel('channels x axes'); ax[0,0].legend(frameon=False)
ax[0,0].set_title('(a) repetition codes, 1500 channels x 3 axes',loc='left')
# (b),(c),(d) non-aligned
def load(n): return [json.loads(l) for l in open(f'scan_nonaligned_n{n}.jsonl')]
for n,a,key,t in ((1,ax[0,1],'min_deficit1','(b) non-aligned axis, n = 1 (41 channels)'),(2,ax[1,0],'min_deficit2','(c) non-aligned axis, n = 2 (11 channels), per site')):
    rows=load(n); idx=sorted(set(r['idx'] for r in rows))
    for i in idx:
        rr=sorted([r for r in rows if r['idx']==i],key=lambda r:r['theta']); th=[r['theta'] for r in rr]; v=[r[key] for r in rr]
        a.plot(th,v,color=C[1] if i==0 else '#c8c8c8',lw=2 if i==0 else 1,zorder=3 if i==0 else 1,label='Newton channel' if i==0 else None)
    ths=sorted(set(r['theta'] for r in rows)); a.plot(ths,[min(r[key] for r in rows if r['theta']==t) for t in ths],color=C[0],label='minimum over channels')
    a.set_ylim(bottom=0); a.set_xlabel(r'rotation angle $\theta$ of the Schmidt axis'); a.set_ylabel(r'$\min_r\,(1-K_c^{1/n})/(1-r^2)$'); a.set_title(t,loc='left'); a.legend(frameon=False)
rows=load(2); idx=sorted(set(r['idx'] for r in rows)); a=ax[1,1]
for i in idx:
    rr=sorted([r for r in rows if r['idx']==i],key=lambda r:r['theta'])
    a.plot([r['theta'] for r in rr],[(r['max_ratio']-1)*1e6 for r in rr],color=C[1] if i==0 else '#c8c8c8',lw=2 if i==0 else 1,marker='o',ms=4,zorder=3 if i==0 else 1,label='Newton channel' if i==0 else ('other channels' if i==1 else None))
a.axhline(0,color=G,lw=1); a.set_xlabel(r'rotation angle $\theta$'); a.set_ylabel(r'$(\max_r K_c(2)/K_c(1)^2-1)\times10^6$'); a.set_title('(d) two-site collective gain',loc='left'); a.legend(frameon=False)
fig.tight_layout(); fig.savefig('fig_supp_scans.pdf'); fig.savefig('fig_supp_scans.png',dpi=150)
