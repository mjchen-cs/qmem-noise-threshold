# Inequality 1 at the two corners for the NON-matching axes (x corner: axes y,z; z corner: axes x,y).
# There l_c is small and 1 - |lambda_c|^2 is the small quantity; F(0) >= 0 analytically and
# dF >= 0 follows class by class from  delta_c (1 + 1/sqrt D_c) - q_c >= 0, checked with Arb (no degeneracy).
import sys, time, sympy as sp
from flint import arb
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+1e-14*(1+abs(lo)+abs(hi)))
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
def class_pos(lam,ax,R):        # lam: tuple of 3 arb components of the class's logical lambda
    l=lam[ax]; q=sum(lam[b]**2 for b in range(3) if b!=ax); D=1-R*R*l*l
    if D.lower()<=0: return None
    v=((1-l*l)*(1+1/D.sqrt()) - q).lower()
    return v if v>=0 else None
# x corner coordinates
sig,mu,tau=sp.symbols('sigma mu tau',nonnegative=True)
u=sig*mu; a=sig**2*tau; b=sig**2*(1-tau); s=sp.Rational(1,2)+u; al=s-a; be=1-s-b; f=1-s
XW=[comp(1-3*s*f,(sig,mu,tau)),comp(s*f,(sig,mu,tau))]
XN=[[comp(e,(sig,mu,tau)) for e in (al**3+be**3, al**3-be**3, (2*s-1)*(1-s*f))],
    [comp(e,(sig,mu,tau)) for e in (al*be*(al+be), al*be*(al-be), s*f*(2*s-1))]]
XB=comp(((1+2*u)*a+(1-2*u)*b-4*u**2-a**2-b**2)/sig**2,(sig,mu,tau))
def check_x(box,ax,h=0.05):
    sg,m,t,R=[iv(*bb) for bb in box]; x=(sg,m,t)
    if XB(x).upper()<0: return ('discard_outside_ball',None)
    if (arb(box[0][0])*box[1][0]).lower()>h: return ('discard_outside_corner',None)
    ms=[]
    for c in (0,1):
        w=XW[c](x); lam=tuple(F(x)/w for F in XN[c]); m=class_pos(lam,ax,R)
        if m is None: return (None,None)
        ms.append(m)
    return ('classwise dF>=0',min(ms))
# z corner coordinates
phi,rho,kap=sp.symbols('phi rho kap',nonnegative=True)
f2=phi**2; s2=1-f2; al2=phi*rho; be2=phi**2*kap
ZW0=comp(1-3*s2*f2,(phi,rho,kap)); ZN0=[comp(e,(phi,rho,kap)) for e in (al2**3+be2**3, al2**3-be2**3, (2*s2-1)*(1-s2*f2))]
ZB=comp(2*(1-phi**2)-rho**2-phi**2*kap**2,(phi,rho,kap))
def check_z(box,ax):
    P,Rh,K,R=[iv(*bb) for bb in box]; x=(P,Rh,K)
    if ZB(x).upper()<0: return ('discard_outside_ball',None)
    w=ZW0(x); lam0=tuple(F(x)/w for F in ZN0)
    S=1-P*P; A=P*Rh*K/S; lx=P*Rh+P*P*K; ly=P*Rh-P*P*K; lz=1-2*P*P   # physical lambda; class 1: (A lx, A ly, lz)
    lam1=(A*lx,A*ly,lz)
    m0=class_pos(lam0,ax,R); m1=class_pos(lam1,ax,R)
    return ('classwise dF>=0',min(m0,m1)) if (m0 is not None and m1 is not None) else (None,None)
