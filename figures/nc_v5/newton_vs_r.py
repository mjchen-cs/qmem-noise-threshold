import os
import sys, numpy as np, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'supplement', 'common_scans'))
from d1_concat import inner_classes
from collective import sector_states, sector_ops, bounds
from scan_repcodes import code_B
probs=[2/3,1/6,1/6,0.0]; cl=inner_classes(3,probs); classes=[(w,pr) for w,pr,l in cl]
rs=np.r_[np.linspace(0,0.99,100),np.linspace(0.991,0.9999,30)]; Km=[];Kp=[]
for r in rs:
    s_=p_=0
    for w,rho in sector_states(classes,r,1):
        w0,Ds=sector_ops(rho,1); s,p=bounds(w0,Ds); s_+=s/2; p_+=p/2
    Km.append(s_); Kp.append(p_)
U,K=code_B(np.array(probs),3,0,rs)
print("Petz>1 window:",rs[np.array(Kp)>1].min(),rs[np.array(Kp)>1].max(), "max Km",max(Km), "max B",np.minimum(U,K).max(), "closed-form Petz matches:",np.max(abs(np.array(Kp)-K)))
json.dump(dict(rs=rs.tolist(),Km=Km,Kp=Kp,U=U.tolist()),open('newton_r.json','w'))
