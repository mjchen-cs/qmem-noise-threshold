# Rigorous x-corner lemma with Arb ball arithmetic (python-flint), depth-first.
# Sufficient condition (proved in the notes):  M = 3 w1 (1-th1) - w0 max(1,rho) max(0, th0-1) >= 0, th1 <= 1, where
#   th_c = (2 eps'/(1+r l_c)) (q_c/delta_c) (2 - delta_c + q_c) bounds e_c/d_c, rho = delta0/delta1.
import pickle, sys, time, os, sympy as sp
from audit import Audit, dfs, HERE
from flint import arb
S=pickle.load(open(os.path.join(HERE,'xcorner_sym.pkl'),'rb'))
sig,mu,tau=sp.symbols('sigma mu tau',nonnegative=True)
def compile_(expr):
    P=sp.Poly(expr,sig,mu,tau); T=[(m,arb(sp.Rational(c).p)/arb(sp.Rational(c).q)) for m,c in zip(P.monoms(),P.coeffs())]
    def F(x):
        acc=arb(0)
        for (i,j,k),c in T: acc+=c*x[0]**i*x[1]**j*x[2]**k
        return acc
    return F
C={k:[compile_(e) for e in S[k]] for k in ('0','1')}
BALL=compile_(S['ball'])
def ball_iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+1e-14*(1+abs(lo)+abs(hi)))
def margin(box,h):
    sg,m,t,r=[ball_iv(*iv) for iv in box]; x=(sg,m,t)
    if BALL(x).upper()<0: return ('discard_outside_ball',None)
    if (arb(box[0][0])*box[1][0]).lower()>h: return ('discard_outside_corner',None)
    ep=1-r*r; th={}; dl={}; W={}
    for k in ('0','1'):
        w,Nx,dh,qh=[F(x) for F in C[k]]
        if dh.lower()<=0: return (None,None)
        l=Nx/w; d=sg*sg*dh/(w*w); q=sg*sg*qh/(w*w)
        th[k]=2*ep/(1+r*l)*(qh/dh)*(2-d+q); dl[k]=dh/(w*w); W[k]=w
    rho=dl['0']/dl['1']; rho_up=max(1.0,float(rho.upper())*(1+1e-13)+1e-15)
    th0m1=max(0.0,float((th['0']-1).upper())*(1+1e-13)+1e-15)
    M=3*W['1']*(1-th['1']) - W['0']*arb(rho_up)*arb(th0m1)
    if (M.lower()>0) and ((1-th['1']).lower()>0): return ('M>0 and th1<1',min(M.lower(),(1-th['1']).lower()))
    return (None,None)
def prove(h,maxdepth=40):
    root=[(0.0,(2*h)**0.5+1e-9),(0.0,0.6),(0.0,1.0),(0.8,1.0)]
    return dfs(lambda b: margin(b,h),root,(0.35,0.6,1.0,0.2),maxdepth,Audit())
if __name__=="__main__":
    h=float(sys.argv[1]) if len(sys.argv)>1 else 0.05
    t0=time.time(); aud=prove(h)
    aud.report('ineq2_xcorner_lemma',f"Inequality 2, x corner, axis x: relaxed bound <= 1 for u = s-1/2 <= {h}, a+b <= {2*h}, r in [0.8,1]",
               f"(sigma,mu,tau,r) in [0,sqrt(2h)] x [0,0.6] x [0,1] x [0.8,1], h={h}; boxes with sigma*mu > h or outside the ball discarded",t0)
