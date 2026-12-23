# Corner lemma for K_code <= 1 ([[5,1,3]]): region sigma^2 <= h around the z corner (the others are images under symmetries).
#  P1 (zeta <= sigma^2): chart I, A1 = A/sigma^2 (zeta = theta sigma^2) = a0(theta) + sigma R1; a0 = 5(16+theta)/32768.
#  P2 (sigma^2 <= zeta <= u0^2): chart II, A2 = A/u^2 (sigma = t u, zeta = u^2) = b0(t) + u R2; b0 = 5(16t^2+1)/32768.
#  P3 (zeta >= u0^2): A(sigma, tau, zeta) itself (F(0)/sigma^2 = A/Q).
# A > 0 together with Q = prod w_c > 0 gives F(0) >= 0. Every check is a closed-form criterion evaluated in Arb.
import sys, time, sympy as sp
from flint import arb
from audit import Audit, dfs
import q513_kcode513 as K
sig,tau,theta,u,t,zeta=K.sig,K.tau,K.theta,K.u,K.t,K.zeta
iv=K.iv
a0=K.A1.subs(sig,0); b0=K.A2.subs(u,0)
R1=sp.cancel((K.A1-a0)/sig); R2=sp.cancel((K.A2-b0)/u)
FA1=K.comp(K.A1,(sig,tau,theta)); FA2=K.comp(K.A2,(u,t,tau)); FA=K.comp(K.A,(sig,tau,zeta))
FR1=K.comp_naive(R1,(sig,tau,theta)); FR2=K.comp_naive(R2,(u,t,tau))
FB0=K.comp_naive(b0,(u,t,tau)); FA0=K.comp_naive(a0,(sig,tau,theta))
c_=4*tau**2-4*tau+3
REAL3=K.comp_naive(2-zeta-sig**2*c_,(sig,tau,zeta))
def P1(box):
    s_,t_,th=[iv(*b) for b in box]
    if K.REAL1((s_,t_,th)).upper()<0: return ('discard_outside_ball',None)
    if not K.wpos(s_,t_): return (None,None)
    v=(FA0((s_,t_,th))+s_*FR1((s_,t_,th))).lower()            # a0 + sigma R1, R1 bounded on the box
    if v>0: return ('a0 + sigma R1 > 0',v)
    v=FA1((s_,t_,th)).lower()
    return ('A1 > 0',v) if v>0 else (None,None)
def P2(box,h):
    u_,t_,ta=[iv(*b) for b in box]
    if K.REAL2((u_,t_,ta)).upper()<0: return ('discard_outside_ball',None)
    sg=t_*u_
    if max(0.0,float(sg.lower()))**2>h: return ("discard_outside_corner",None)
    if not K.wpos(iv(max(0.0,float(sg.lower())),float(sg.upper())),ta): return (None,None)
    v=(FB0((u_,t_,ta))+u_*FR2((u_,t_,ta))).lower()
    if v>0: return ('b0 + u R2 > 0',v)
    v=FA2((u_,t_,ta)).lower()
    return ('A2 > 0',v) if v>0 else (None,None)
def P3(box):
    s_,t_,z_=[iv(*b) for b in box]
    if REAL3((s_,t_,z_)).upper()<0: return ('discard_outside_ball',None)
    if not K.wpos(s_,t_): return (None,None)
    v=FA((s_,t_,z_)).lower()
    return ('A > 0',v) if v>0 else (None,None)
if __name__=="__main__":
    h=float(sys.argv[1]); u0=float(sys.argv[2]); sm=h**0.5+1e-9
    for name,chk,root,sc in (("P1",P1,[(0.0,sm),(0.0,1.0),(0.0,1.0)],(sm,1.0,1.0)),
                             ("P2",lambda b: P2(b,h),[(0.0,u0),(0.0,1.0),(0.0,1.0)],(u0,1.0,1.0)),
                             ("P3",P3,[(0.0,sm),(0.0,1.0),(u0*u0,2.0)],(sm,1.0,2.0))):
        t0=time.time(); a=dfs(chk,root,sc,44,Audit())
        a.report(f"q513_kcode_corner_{name}",f"[[5,1,3]] K_code <= 1 near the z corner (sigma^2 <= {h}), piece {name}",str(root),t0)
