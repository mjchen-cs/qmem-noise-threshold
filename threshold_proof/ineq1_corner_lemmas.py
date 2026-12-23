# Inequality 1 (r in [0,0.8]) on the two corner regions, all three axes.  F(r) = F(0) + dF(r) with F(0) >= 0
# (ineq1_r0_proof.py); here dF >= 0 (or F > 0 directly) is certified with Arb on:
#   z corner s >= 0.75:      axis z (ineq1_corners.check_z), axes x, y (ineq1_corners_cross.check_z, class by class);
#   x corner h = 0.1 (u = s-1/2 <= 0.1, a+b = 1-alpha-beta <= 0.2):
#                            axis x (ineq1_corners.check_x), axis z (class by class), axis y (class by class or full F).
# Root boxes: x corner (sigma,mu,tau,r) with sigma^2 = a+b <= 2h, mu <= mumax (the ball forces
#   4 mu^2 <= 1 + 2 mu sigma + sigma^2 (2 tau - 2 tau^2 - 1) <= 1 + 2 mu sigma, i.e. mu <= (sigma + sqrt(sigma^2+4))/4);
#   z corner (phi,rho,kap,r) with phi^2 = f <= 0.25, rho <= sqrt 2 (ball), kap in [0,1].
import sys, time
from flint import arb
from audit import Audit, dfs
import ineq1_corners as M, ineq1_corners_cross as C
def check_xy(box,h):
    sg,m,t,R=[C.iv(*bb) for bb in box]; x=(sg,m,t)
    if C.XB(x).upper()<0: return ('discard_outside_ball',None)
    if (arb(box[0][0])*box[1][0]).lower()>h: return ('discard_outside_corner',None)
    lams=[]; ms=[]
    for c in (0,1):
        w=C.XW[c](x); lam=tuple(F(x)/w for F in C.XN[c]); lams.append((w,lam)); ms.append(C.class_pos(lam,1,R))
    if all(v is not None for v in ms): return ('classwise dF>=0',min(ms))
    Ftot=arb(0)
    for (w,lam),mult in zip(lams,(1,3)):
        l=lam[1]; q=lam[0]**2+lam[2]**2; D=1-R*R*l*l
        if D.lower()<=0: return (None,None)
        Ftot+=mult*w*((1-l*l)/D-q/D.sqrt())
    return ('F>0',Ftot.lower()) if Ftot.lower()>0 else (None,None)
if __name__=="__main__":
    h=0.1; sm=(2*h)**0.5+1e-9; mumax=(sm+(sm*sm+4)**0.5)/4+1e-6
    xroot=[(0.0,sm),(0.0,mumax),(0.0,1.0),(0.0,0.8)]; xsc=(sm,mumax,1.0,0.8)
    zroot=[(0.0,0.25**0.5+1e-9),(0.0,2**0.5+1e-9),(0.0,1.0),(0.0,0.8)]; zsc=(0.5,1.4,1.0,0.8)
    xdom=f"x corner u <= {h}, a+b <= {2*h}: (sigma,mu,tau,r) in [0,{sm:.6f}] x [0,{mumax:.6f}] x [0,1] x [0,0.8]"
    zdom="z corner s >= 0.75: (phi,rho,kap,r) in [0,0.5] x [0,sqrt 2] x [0,1] x [0,0.8]"
    jobs=[('ineq1_xcorner_axis_x',lambda b: M.check_x(b,h),xroot,xsc,xdom,46),
          ('ineq1_xcorner_axis_y',lambda b: check_xy(b,h),xroot,xsc,xdom,48),
          ('ineq1_xcorner_axis_z',lambda b: C.check_x(b,2,h),xroot,xsc,xdom,44),
          ('ineq1_zcorner_axis_x',lambda b: C.check_z(b,0),zroot,zsc,zdom,44),
          ('ineq1_zcorner_axis_y',lambda b: C.check_z(b,1),zroot,zsc,zdom,44),
          ('ineq1_zcorner_axis_z',M.check_z,zroot,zsc,zdom,46)]
    sel=sys.argv[1:] or [j[0] for j in jobs]
    for name,chk,root,sc,dom,md in jobs:
        if name not in sel: continue
        t0=time.time(); aud=dfs(chk,root,sc,md,Audit())
        aud.report(name,"Inequality 1: Petz_code <= 1 (F >= 0) on the corner region, axis "+name[-1],dom,t0)
