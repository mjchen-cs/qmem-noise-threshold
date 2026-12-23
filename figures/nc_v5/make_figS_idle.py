# Supplementary figure (Section S20): idle channel of the nine Wukong 180 memory qubits (single-qubit twirled echo trains).
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'lines.linewidth':1.3})
import os
D=os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))
d=json.load(open(os.path.join(D, 'IDLE_origin_p1_c3', 'lambda.json'))); Ns=np.array(d['Ns']); mem=[3,98,102,2,70,64,106,104,138]
cmap=plt.get_cmap('Blues'); fig,a=plt.subplots(figsize=(3.4,2.4)); x=np.where(Ns==0,1,Ns); cross=[]
for k,q in enumerate(mem):
    l=d['lam'][str(q)]; S=sum((np.array(l[b])/l[b][0])**2 for b in 'XYZ')
    a.plot(x,S,'-o',ms=2.5,color=cmap(0.4+0.6*k/len(mem)))
    i=np.argmax(S<1); cross.append(np.exp(np.interp(1,[S[i],S[i-1]],[np.log(Ns[i]),np.log(Ns[i-1])])))
a.axhline(1,color='k',lw=0.8); a.axhspan(0,1,color='#ececec',lw=0)
a.set_xscale('log'); a.set_xticks([1,2,4,8,16,32,64,128,256]); a.set_xticklabels(['0','2','4','8','16','32','64','128','256'])
a.set_xlabel('echo pairs $N$'); a.set_ylabel(r'$\sum\lambda^2$ of the stored memory'); a.set_ylim(0,3)
print("crossings",np.round(cross),np.median(cross)); fig.tight_layout(); fig.savefig('fig_supp_idle.pdf')
