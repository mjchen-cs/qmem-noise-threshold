# Inequality 1 corner lemmas (r in [0,0.8]):  F(r) = F(0) + dF(r),  F(0) >= 0 analytically (see README),
#   dF(r) = sum_c w_c l_c^2 c(D_c) (delta_c (1 + 1/sqrt D_c) - q_c) r^2,  c(D) = 1/(sqrt D (1 + sqrt D)).
# Prove dF >= 0 on the corner regions with Arb, after dividing out r^2 and the corner scale.
import pickle, sys, time, os, sympy as sp
from audit import HERE
from flint import arb
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+1e-14*(1+abs(lo)+abs(hi)))
def term(l,dl,q,R):
    D=1-R*R*l*l; sD=D.sqrt(); return l*l/(sD*(1+sD))*(dl*(1+1/sD)-q)
# ---------- x corner: sigma^2 = a+b, a = sigma^2 tau, u = sigma mu  (u <= 0.05, a+b <= 0.1)
S=pickle.load(open(os.path.join(HERE,'xcorner_sym.pkl'),'rb')); sig,mu,tau=sp.symbols('sigma mu tau',nonnegative=True)
def comp(expr,syms):
    P=sp.Poly(sp.expand(expr),*syms); T=[(m,arb(sp.Rational(c).p)/arb(sp.Rational(c).q)) for m,c in zip(P.monoms(),P.coeffs())]
    def F(x):
        acc=arb(0)
        for e,c in T:
            t=c
            for xi,ei in zip(x,e): t*=xi**ei
            acc+=t
        return acc
    return F
CX={k:[comp(e,(sig,mu,tau)) for e in S[k]] for k in ('0','1')}; BALLX=comp(S['ball'],(sig,mu,tau))
def check_x(box,h):
    sg,m,t,R=[iv(*b) for b in box]; x=(sg,m,t)
    if BALLX(x).upper()<0: return ('discard_outside_ball',None)
    if (arb(box[0][0])*box[1][0]).lower()>h: return ('discard_outside_corner',None)
    tot=arb(0)
    for k,mult in (('0',1),('1',3)):
        w,Nx,dh,qh=[F(x) for F in CX[k]]
        l=Nx/w; tot+=mult*w*term(l,dh/(w*w),qh/(w*w),R)     # = mult*w*term with delta,q divided by sigma^2
    return ('dF>0',tot.lower()) if tot.lower()>0 else (None,None)
# ---------- z corner: f = phi^2, alpha = phi rho, beta = phi^2 kap   (s >= 0.75)
phi,rho,kap=sp.symbols('phi rho kap',nonnegative=True)
f=phi**2; s=1-f; al=phi*rho; be=phi**2*kap
w0=sp.expand(1-3*s*f); N0=[sp.expand(e) for e in (al**3+be**3, al**3-be**3, (2*s-1)*(1-s*f))]
dw0=sp.cancel(sp.expand(w0**2-N0[2]**2)/phi**6); qw0=sp.cancel(sp.expand(N0[0]**2+N0[1]**2)/phi**6)
W0,DW0,QW0,NZ0=[comp(e,(phi,rho,kap)) for e in (w0,dw0,qw0,N0[2])]; BALLZ=comp(2*(1-phi**2)-rho**2-phi**2*kap**2,(phi,rho,kap))
def check_z(box):
    P,Rh,K,R=[iv(*b) for b in box]; x=(P,Rh,K)
    if BALLZ(x).upper()<0: return ('discard_outside_ball',None)
    Sx=1-P*P; w=W0(x)
    # class 0, divided by phi^4:  w0 * term(l0, phi^2 * dw0/w0^2, phi^2 * qw0/w0^2)
    t0=w*term(NZ0(x)/w, P*P*DW0(x)/(w*w), P*P*QW0(x)/(w*w), R)
    # classes 1-3, divided by phi^4: 3 S * term(l1, 4 S, q1/phi^2),  q1/phi^2 = 2 phi^2 rho^2 kap^2 (rho^2 + phi^2 kap^2)/S^2
    l1=1-2*P*P; q1n=2*P*P*Rh*Rh*K*K*(Rh*Rh+P*P*K*K)/(Sx*Sx)
    t1=3*Sx*term(l1,4*Sx,q1n,R)
    v=(t0+t1).lower(); return ('dF>0',v) if v>0 else (None,None)
